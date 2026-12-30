"""Calibrate a helium-filled capsule to the LVR-15 H5/3 neutron field.

Run in the OpenMC environment with OPENMC_CROSS_SECTIONS set, or pass
--cross-sections /path/to/cross_sections.xml. See --help for run options.
The default fits every reported flux interval. Use --hold-out-fast-tail
to fit the three main groups and reserve the above-1-MeV flux as a check.

Flux targets: Skálová et al. (2026), Table 8, H5/3.
https://doi.org/10.3390/ph19040619
Thermal and epithermal starting shapes: IAEA, Nuclear Reactions and
Neutron Activation Analysis, section 2.6.
https://www-nds.iaea.org/naa/rcm1/NucReacNAA.pdf
OpenMC tally units: https://docs.openmc.org/en/v0.15.3/usersguide/tallies.html
"""

import argparse
import json
import math
import tempfile
import warnings
from pathlib import Path

import numpy as np
import openmc
from scipy.optimize import nnls

TEMPERATURE_K = 293.0
CAPSULE_INNER_RADIUS_CM = 0.30
CAPSULE_INNER_HALF_HEIGHT_CM = 1.00
CAPSULE_WALL_THICKNESS_CM = 0.05
TARGET_RADIUS_CM = 0.25
TARGET_MASS_G = 0.100
TARGET_PACKED_DENSITY = 2.00  # g/cm³, used to locate the support
SUPPORT_THICKNESS_CM = 0.010
DEFAULT_SOURCE_RADIUS_CM = 1.5
DEFAULT_WATER_RADIUS_CM = 10.0
REFERENCE_INNER_RADIUS_CM = 0.40
REFERENCE_OUTER_RADIUS_CM = 0.60
REFERENCE_HALF_HEIGHT_CM = 0.50
REFERENCE_VOLUME_CM3 = (
    math.pi * (REFERENCE_OUTER_RADIUS_CM**2 - REFERENCE_INNER_RADIUS_CM**2)
    * 2 * REFERENCE_HALF_HEIGHT_CM
)

GROUP_NAMES = ("thermal", "epithermal", "fast")
GROUP_EDGES_EV = (0.0, 0.5, 1.0e5, 2.0e7)
TARGET_FLUX = np.array([7.03e13, 3.83e13, 3.02e13])  # n/cm²/s
TAIL_EDGES_EV = (1.0e6, GROUP_EDGES_EV[-1])
TARGET_TAIL_FLUX = 1.44e13  # n/cm²/s, overlaps the fast group
BOLTZMANN_EV_PER_K = 8.617333262e-5
WATT_A_EV = 9.88e5
WATT_B_PER_EV = 2.249e-6


def build_model(cross_sections, water_radius_cm, batches, particles, *,
                target_mass_g=TARGET_MASS_G, include_support=True):
    """Build the blank capsule and a fixed water annulus for scoring flux."""
    silica = openmc.Material(name="Fused silica")
    silica.add_element("Si", 1.0)
    silica.add_element("O", 2.0)
    silica.set_density("g/cm3", 2.20)

    helium = openmc.Material(name="Helium")
    helium.add_nuclide("He4", 1.0)
    helium.set_density("g/cm3", 1.66e-4)

    water = openmc.Material(name="Light water")
    water.add_element("H", 2.0)
    water.add_element("O", 1.0)
    water.set_density("g/cm3", 0.9982)
    water.add_s_alpha_beta("c_H_in_H2O")

    materials = openmc.Materials([silica, helium, water])
    materials.cross_sections = str(cross_sections)

    inside = (
        -openmc.ZCylinder(r=CAPSULE_INNER_RADIUS_CM)
        & +openmc.ZPlane(z0=-CAPSULE_INNER_HALF_HEIGHT_CM)
        & -openmc.ZPlane(z0=CAPSULE_INNER_HALF_HEIGHT_CM)
    )
    outside_half_height = CAPSULE_INNER_HALF_HEIGHT_CM + CAPSULE_WALL_THICKNESS_CM
    capsule = (
        -openmc.ZCylinder(r=CAPSULE_INNER_RADIUS_CM + CAPSULE_WALL_THICKNESS_CM)
        & +openmc.ZPlane(z0=-outside_half_height)
        & -openmc.ZPlane(z0=outside_half_height)
    )

    powder_height = target_mass_g / (TARGET_PACKED_DENSITY * math.pi * TARGET_RADIUS_CM**2)
    support_top = -powder_height / 2
    support = (
        -openmc.ZCylinder(r=TARGET_RADIUS_CM, name="Bed edge")
        & +openmc.ZPlane(z0=support_top - SUPPORT_THICKNESS_CM)
        & -openmc.ZPlane(z0=support_top, name="Bed bottom")
    )

    reference = (
        +openmc.ZCylinder(r=REFERENCE_INNER_RADIUS_CM)
        & -openmc.ZCylinder(r=REFERENCE_OUTER_RADIUS_CM)
        & +openmc.ZPlane(z0=-REFERENCE_HALF_HEIGHT_CM)
        & -openmc.ZPlane(z0=REFERENCE_HALF_HEIGHT_CM)
    )
    boundary = openmc.Sphere(r=water_radius_cm, boundary_type="vacuum")
    reference_cell = openmc.Cell(name="Flux reference annulus", fill=water, region=reference)
    reference_cell.volume = REFERENCE_VOLUME_CM3
    cells = [
        openmc.Cell(name="Capsule walls and end caps", fill=silica, region=capsule & ~inside),
        openmc.Cell(name="Powder support disk", fill=silica, region=support),
        openmc.Cell(name="Helium blank", fill=helium, region=inside & ~support),
        reference_cell,
        openmc.Cell(name="Surrounding water", fill=water, region=-boundary & ~capsule & ~reference),
    ]

    if not include_support:
        # The geometry sweep constructs the entire insert, including supports.
        cells[2].region = inside
        cells.pop(1)

    reference_filter = openmc.CellFilter(reference_cell)
    group_flux = openmc.Tally(name="reference_group_flux")
    group_flux.filters = [reference_filter, openmc.EnergyFilter(GROUP_EDGES_EV)]
    group_flux.scores = ["flux"]
    tail_flux = openmc.Tally(name="reference_above_1_mev")
    tail_flux.filters = [reference_filter, openmc.EnergyFilter(TAIL_EDGES_EV)]
    tail_flux.scores = ["flux"]

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.energy_mode = "continuous-energy"
    settings.temperature = {"default": TEMPERATURE_K, "method": "nearest"}
    settings.batches = batches
    settings.particles = particles
    settings.output = {"tallies": False}

    return openmc.Model(openmc.Geometry(cells), materials, settings, openmc.Tallies([group_flux, tail_flux]))


def watt_spectrum(lower_ev, upper_ev):
    energy = np.geomspace(lower_ev, upper_ev, 601)
    pdf = np.exp(-energy / WATT_A_EV) * np.sinh(np.sqrt(WATT_B_PER_EV * energy))
    return openmc.stats.Tabular(energy.tolist(), pdf.tolist())


def energy_spectra(hold_out_fast_tail):
    """Make per-eV probability distributions for the trial source groups."""
    thermal = np.linspace(GROUP_EDGES_EV[0], GROUP_EDGES_EV[1], 501)
    thermal_pdf = thermal * np.exp(-thermal / (BOLTZMANN_EV_PER_K * TEMPERATURE_K))
    epi = np.geomspace(GROUP_EDGES_EV[1], GROUP_EDGES_EV[2], 601)
    spectra = [
        openmc.stats.Tabular(thermal.tolist(), thermal_pdf.tolist()),
        openmc.stats.Tabular(epi.tolist(), (1.0 / epi).tolist()),
    ]
    if hold_out_fast_tail:
        names = GROUP_NAMES
        spectra.append(watt_spectrum(*GROUP_EDGES_EV[2:]))
    else:
        names = (*GROUP_NAMES[:2], "fast_below_1_mev", "above_1_mev")
        spectra.extend([
            watt_spectrum(GROUP_EDGES_EV[2], TAIL_EDGES_EV[0]),
            watt_spectrum(*TAIL_EDGES_EV),
        ])
    for spectrum in spectra:
        spectrum.normalize()
    return names, spectra


def surface_sources(spectra, weights, count, radius_cm):
    """Use equal-weight Fibonacci sphere points to approximate surface births."""
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    sources = []
    active_spectra = [(spectrum, weight) for spectrum, weight in zip(spectra, weights) if weight > 0]
    for i in range(count):
        z = 1.0 - 2.0 * (i + 0.5) / count
        radial = math.sqrt(1.0 - z * z)
        phi = i * golden_angle
        normal = (radial * math.cos(phi), radial * math.sin(phi), z)
        location = tuple(radius_cm * component for component in normal)
        inward = tuple(-component for component in normal)
        direction = openmc.stats.PolarAzimuthal(
            mu=openmc.stats.PowerLaw(0.0, 1.0, 1.0),
            phi=openmc.stats.Uniform(0.0, 2.0 * math.pi),
            reference_uvw=inward,
        )
        # Keep total source strength equal to one so tallies are per neutron.
        for spectrum, weight in active_spectra:
            sources.append(openmc.IndependentSource(
                space=openmc.stats.Point(location),
                angle=direction,
                energy=spectrum,
                strength=weight / count,
            ))
    return sources


def run_case(model, spectra, weights, seed, directory, args):
    """Return group and tail track lengths per source neutron per cm³."""
    model.settings.source = surface_sources(spectra, weights, args.surface_points, args.source_radius_cm)
    model.settings.seed = seed
    print(f"Running {directory.name} (seed {seed})", flush=True)
    statepoint = model.run(
        cwd=directory,
        threads=args.threads,
        geometry_debug=args.geometry_debug,
        openmc_exec=args.openmc_exec,
        output=args.verbose,
    )
    # StatePoint recreates the same filters as the model using their saved IDs.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=openmc.IDWarning)
        with openmc.StatePoint(statepoint, autolink=False) as result:
            groups = result.get_tally(name="reference_group_flux")
            tail = result.get_tally(name="reference_above_1_mev")
            flux = np.r_[groups.mean.ravel(), tail.mean.item()] / REFERENCE_VOLUME_CM3
            std_dev = np.r_[groups.std_dev.ravel(), tail.std_dev.item()] / REFERENCE_VOLUME_CM3
    return flux, std_dev


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cross-sections", type=Path, help="Use this cross_sections.xml")
    parser.add_argument("--output-dir", type=Path, default=Path("he_runs"))
    parser.add_argument("--water-radius-cm", type=float, default=DEFAULT_WATER_RADIUS_CM)
    parser.add_argument("--source-radius-cm", type=float, default=DEFAULT_SOURCE_RADIUS_CM)
    parser.add_argument("--surface-points", type=int, default=256)
    parser.add_argument("--batches", type=int, default=50)
    parser.add_argument("--particles", type=int, default=20_000, help="Histories per batch")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=110003)
    parser.add_argument("--tolerance-pct", type=float, default=2.0, help="Match tolerance for fitted groups")
    parser.add_argument(
        "--hold-out-fast-tail", action="store_true",
        help="Use the above-1-MeV flux as a check on the single Watt spectrum",
    )
    parser.add_argument("--openmc-exec", default="openmc")
    parser.add_argument("--geometry-debug", action="store_true")
    parser.add_argument("--verbose", action="store_true", help="Show OpenMC transport output")
    args = parser.parse_args()

    cross_sections = args.cross_sections or openmc.config.get("cross_sections")
    if cross_sections is None:
        parser.error("Set OPENMC_CROSS_SECTIONS or pass --cross-sections.")
    cross_sections = Path(cross_sections).expanduser().resolve()
    if not cross_sections.is_file():
        parser.error(f"Cannot read the cross-section index {cross_sections}")
    capsule_corner = math.hypot(
        CAPSULE_INNER_RADIUS_CM + CAPSULE_WALL_THICKNESS_CM,
        CAPSULE_INNER_HALF_HEIGHT_CM + CAPSULE_WALL_THICKNESS_CM,
    )
    if not all(map(math.isfinite, (args.source_radius_cm, args.water_radius_cm))):
        parser.error("Use finite source and water radii.")
    if not capsule_corner < args.source_radius_cm < args.water_radius_cm:
        parser.error("Place the source sphere outside the capsule and inside the water sphere.")
    if args.batches < 2 or min(args.particles, args.threads, args.surface_points, args.seed) < 1:
        parser.error("Use at least two batches and positive particles, threads, points, and seed.")
    if not math.isfinite(args.tolerance_pct) or args.tolerance_pct <= 0:
        parser.error("Use a positive match tolerance.")

    openmc.config["cross_sections"] = cross_sections
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="h53_", dir=args.output_dir.resolve()))
    model = build_model(cross_sections, args.water_radius_cm, args.batches, args.particles)
    source_names, spectra = energy_spectra(args.hold_out_fast_tail)

    # Each column measures how one birth-energy group populates all tally bins.
    responses = []
    response_std_devs = []
    for offset, (group, spectrum) in enumerate(zip(source_names, spectra)):
        mean, std_dev = run_case(model, [spectrum], [1.0], args.seed + offset, run_dir / f"basis_{group}", args)
        responses.append(mean)
        response_std_devs.append(std_dev)
    response = np.column_stack(responses)
    response_std_dev = np.column_stack(response_std_devs)

    targets = np.r_[TARGET_FLUX, TARGET_TAIL_FLUX]
    if args.hold_out_fast_tail:
        fit_response = response[:3]
        fit_targets = TARGET_FLUX
    else:
        # Fit two disjoint fast intervals so the >1 MeV flux contributes once.
        fit_response = response.copy()
        fit_response[2] -= fit_response[3]
        fit_targets = targets.copy()
        fit_targets[2] -= fit_targets[3]

    # Fit rates in n/s using relative flux error and nonnegative strengths.
    flux_scale = TARGET_FLUX.sum()
    scaled_response = fit_response * flux_scale / fit_targets[:, None]
    scaled_rates, _ = nnls(scaled_response, np.ones(len(fit_targets)))
    source_rates = scaled_rates * flux_scale
    total_source_rate = source_rates.sum()
    if total_source_rate <= 0:
        raise RuntimeError("No source rate could be fitted. Check the basis flux tallies and history count.")

    weights = source_rates / total_source_rate
    validation_seed = args.seed + len(spectra)
    validation_mean, validation_std_dev = run_case(
        model, spectra, weights, validation_seed, run_dir / "validation", args
    )
    predicted = response @ source_rates
    measured = validation_mean * total_source_rate
    measured_std_dev = validation_std_dev * total_source_rate
    errors_pct = 100 * (measured / targets - 1)
    names = (*GROUP_NAMES, "above_1_mev")
    checked_errors = errors_pct[:3] if args.hold_out_fast_tail else errors_pct
    match = bool(np.all(np.abs(checked_errors) <= args.tolerance_pct))

    report = {
        "openmc_version": openmc.__version__,
        "cross_sections": str(cross_sections),
        "water_radius_cm": args.water_radius_cm,
        "source_radius_cm": args.source_radius_cm,
        "reference_volume_cm3": REFERENCE_VOLUME_CM3,
        "surface_points": args.surface_points,
        "batches": args.batches,
        "particles_per_batch": args.particles,
        "basis_seed": args.seed,
        "validation_seed": validation_seed,
        "source_group_order": source_names,
        "tally_group_order": names,
        "response_per_cm2_per_source_neutron": response.tolist(),
        "response_std_dev": response_std_dev.tolist(),
        "source_rates_per_s": dict(zip(source_names, source_rates.tolist())),
        "source_birth_probabilities": dict(zip(source_names, weights.tolist())),
        "total_source_rate_per_s": float(total_source_rate),
        "fast_tail_used_in_fit": not args.hold_out_fast_tail,
        "tolerance_pct": args.tolerance_pct,
        "validation_within_tolerance": match,
        "flux_comparison": {
            name: {
                "target": float(targets[i]),
                "basis_prediction": float(predicted[i]),
                "validation": float(measured[i]),
                "validation_std_dev": float(measured_std_dev[i]),
                "validation_error_pct": float(errors_pct[i]),
            }
            for i, name in enumerate(names)
        },
    }
    report_path = run_dir / "calibration.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nTotal fitted source rate: {total_source_rate:.5e} n/s")
    print("Group              Target       Validation       1σ (MC)    Error")
    for name, target, value, std_dev, error in zip(names, targets, measured, measured_std_dev, errors_pct):
        print(f"{name:15s} {target:12.4e} {value:14.4e} {std_dev:13.3e} {error:+7.2f}%")
    if args.hold_out_fast_tail:
        print("\nThe above-1-MeV row is held out of the fit.")
    status = "within" if match else "outside"
    print(f"Fitted fluxes: {status} the {args.tolerance_pct:g}% tolerance.")
    print(f"Results: {report_path}")


if __name__ == "__main__":
    main()
