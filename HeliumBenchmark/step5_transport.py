"""OpenMC initial-composition transport, H5/3 blank and fresh oxide beds."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import tempfile
import warnings

import numpy as np
import openmc

import he_h53_benchmark as he
from check_helium import DEFAULT_FIT, HERE, source

# Skálová et al., doi:10.3390/ph19040619, Tables 9 and 12. The project
# draft treats the assay as mass percent of Gd. Gd152 <0.001% set to zero.
GD_WT = dict(Gd154=0.010, Gd155=0.180, Gd156=0.360, Gd157=0.250, Gd158=1.0, Gd160=98.2)
NA = openmc.data.AVOGADRO


@dataclass(frozen=True)
class Case:
    oxide_mg: float
    gd160_mg: float | None
    hours: float
    power_mw: float | None
    reported_gbq: float | None


CASES = {
    "1_1": Case(46.4, 39.6, 145.50, 9.40, 5.6),
    "8_1": Case(98.3, 84.0, 286.40, 9.67, 21.8),
    "baseline": Case(100.0, None, 168.0, None, None),
    "dilute": Case(100.0, None, 168.0, None, None),
}


def oxide(fraction):
    """Gd2O3 with the packed bulk density, He in the dilute test only."""
    mol = {k: w / openmc.data.atomic_mass(k) for k, w in GD_WT.items()}
    total = sum(mol.values())
    stoich = {k: 2 * n / total for k, n in mol.items()}
    molar_mass = 3 * openmc.data.atomic_weight("O") + 200 / total
    rho = he.TARGET_PACKED_DENSITY * fraction
    he_rho = 1.66e-4 * (1 - fraction)
    mat = openmc.Material(name="Packed gadolinium oxide")
    for isotope, count in stoich.items():
        mat.add_nuclide(isotope, count)
    mat.add_element("O", 3.0)
    if he_rho:
        mat.add_nuclide("He4", he_rho / openmc.data.atomic_mass("He4") * molar_mass / rho)
    mat.set_density("g/cm3", rho + he_rho)
    return mat


def tally(model, name, filters, score, nuclides=None):
    t = openmc.Tally(name=name)
    t.filters = filters
    t.scores = [score]
    t.estimator = "tracklength"
    if nuclides:
        t.nuclides = list(nuclides)
    model.tallies.append(t)


def build(case_id, xs, particles, batches, *, water_cm=he.DEFAULT_WATER_RADIUS_CM):
    case = CASES[case_id]
    mass = case.oxide_mg / 1000
    volume = mass / he.TARGET_PACKED_DENSITY
    height = volume / (math.pi * he.TARGET_RADIUS_CM**2)
    if height / 2 + he.SUPPORT_THICKNESS_CM >= he.CAPSULE_INNER_HALF_HEIGHT_CM:
        raise ValueError("Bed or disk would cross end cap")
    model = he.build_model(xs, water_cm, batches, particles, target_mass_g=mass)
    fraction = 1.0e-4 if case_id == "dilute" else 1.0
    material = oxide(fraction)
    material.volume = volume
    model.materials.append(material)
    surfaces = {s.name: s for s in model.geometry.get_all_surfaces().values()}
    blank = model.geometry.get_cells_by_name("Helium blank")[0]
    edge = surfaces["Bed edge"]
    middle = openmc.ZCylinder(r=edge.r / math.sqrt(2))
    planes = [surfaces["Bed bottom"]] + [
        openmc.ZPlane(z0=height * (i / 3 - 0.5)) for i in (1, 2, 3)
    ]
    bed = -edge & +planes[0] & -planes[-1]
    blank.region &= ~bed
    blank.name = "Helium headspace"
    cells = []
    for z, level in enumerate(("lower", "middle", "upper")):
        for ring, radial in (("core", -middle), ("rim", +middle & -edge)):
            cell = openmc.Cell(
                name=f"{level}_{ring}", fill=material, region=radial & +planes[z] & -planes[z + 1]
            )
            cell.volume = volume / 6
            cells.append(cell)
            model.geometry.root_universe.add_cell(cell)
    # Independent whole-bed tallies preserve inter-region covariance.
    whole = openmc.MaterialFilter(material)
    zones = openmc.CellFilter(cells)
    energy = model.tallies[0].filters[1]
    for name, region in [("bed", whole), ("zones", zones)]:
        tally(model, name + "_capture", [region], "(n,gamma)", GD_WT)
        tally(model, name + "_flux", [region, energy], "flux")
    tally(model, "gd160_groups", [whole, energy], "(n,gamma)", ["Gd160"])
    if case_id == "dilute":
        # Independent flux fold. Use the 294 K MT=102 pointwise evaluation,
        # multiplied by the actual Gd160 atom density only in postprocessing.
        library = openmc.data.DataLibrary.from_xml(xs)
        path = library.get_by_material("Gd160", "neutron")["path"]
        nuclide = openmc.data.IncidentNeutron.from_hdf5(path)
        func = nuclide[102].xs["294K"]
        fold = openmc.EnergyFunctionFilter(func.x, func.y)
        tally(model, "sigma_phi", [whole, fold], "flux")
    density = material.get_nuclide_atom_densities()
    atoms = {k: float(density[k] * 1e24 * volume) for k in GD_WT}
    gd160_mg = atoms["Gd160"] / NA * openmc.data.atomic_mass("Gd160") * 1000
    np.testing.assert_allclose(sum(c.volume for c in cells), volume)
    mass_check = material.get_mass() - volume * (1 - fraction) * 1.66e-4
    np.testing.assert_allclose(mass_check, mass * fraction, rtol=1e-5)
    if case.gd160_mg is not None and abs(gd160_mg / case.gd160_mg - 1) > 0.001:
        raise ValueError("Gd160 inventory differs by more than the project tolerance of 0.1%")
    for z, cell in enumerate(cells):
        point = ((0.1, 0.22)[z % 2], 0.0, (z // 2 - 1) * height / 3)
        if model.geometry.find(point)[-1] != cell:
            raise ValueError(f"Geometry mismatch in {cell.name}")
    meta = dict(
        conditions=asdict(case),
        water_cm=water_cm,
        oxide_mg_modeled=mass_check * 1000,
        volume_cm3=volume,
        height_cm=height,
        region_order=[c.name for c in cells],
        gd160_mg_modeled=gd160_mg,
        atoms=atoms,
        nuclides=list(GD_WT),
    )
    return model, meta


def run(args, case_id, index, *, update=None):
    openmc.reset_auto_ids()
    xs = Path(openmc.config["cross_sections"])
    fit = json.loads(args.fit.read_text())
    corner = math.hypot(
        he.CAPSULE_INNER_RADIUS_CM + he.CAPSULE_WALL_THICKNESS_CM,
        he.CAPSULE_INNER_HALF_HEIGHT_CM + he.CAPSULE_WALL_THICKNESS_CM,
    )
    if not corner < fit["source_radius_cm"] < fit["water_radius_cm"]:
        raise ValueError("Calibrated source must be outside the capsule and inside the water")
    model, result = build(
        case_id, xs, args.particles, args.batches, water_cm=fit["water_radius_cm"]
    )
    if update is not None:
        update(model, result)
    model.settings.source, rate = source(args.fit)
    model.settings.seed = seed = args.seed + index
    dest = args.directory / case_id
    print(f"{case_id}: seed {seed}, {args.particles * args.batches:,} histories", flush=True)
    point = model.run(cwd=dest, threads=args.threads, geometry_debug=args.debug, output=args.debug)
    result.update(
        case=case_id,
        seed=seed,
        batches=args.batches,
        particles=args.particles,
        fit=args.fit.name,
        fit_sha256=hashlib.sha256(args.fit.read_bytes()).hexdigest(),
        rate_per_s=rate,
        openmc_version=openmc.__version__,
        xs=str(xs),
        source_cm=fit["source_radius_cm"],
        tallies={},
    )
    with warnings.catch_warnings(), openmc.StatePoint(point, autolink=False) as sp:
        warnings.filterwarnings("ignore", category=openmc.IDWarning)
        for t in model.tallies:
            saved = sp.get_tally(name=t.name)
            result["tallies"][t.name] = dict(
                mean=saved.mean.ravel().tolist(), sd=saved.std_dev.ravel().tolist()
            )
    tallies = result["tallies"]
    cap = np.array(tallies["bed_capture"]["mean"])
    np.testing.assert_allclose(
        cap, np.reshape(tallies["zones_capture"]["mean"], (6, len(GD_WT))).sum(0), rtol=1e-8
    )
    np.testing.assert_allclose(cap[-1], sum(tallies["gd160_groups"]["mean"]), rtol=1e-8)
    if "sigma_phi" in tallies:
        fold = (
            tallies["sigma_phi"]["mean"][0]
            * result["atoms"]["Gd160"]
            * 1e-24
            / result["volume_cm3"]
        )
        result["fold_rate_per_s"] = fold * rate
        print("dilute direct vs fold (%)", (cap[-1] / fold - 1) * 100)
    (dest / "transport.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"Gd160 {cap[-1] * rate:.5e}/s, MC SE {100 * tallies['bed_capture']['sd'][-1] / cap[-1]:.2f}%",
        flush=True,
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", type=Path, default=DEFAULT_FIT)
    p.add_argument("--output", type=Path, default=HERE.parent.parent / "he_runs")
    p.add_argument("--batches", type=int, default=50)
    p.add_argument("--particles", type=int, default=20000, help="per batch")
    p.add_argument("--seed", type=int, default=57001)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--debug", action="store_true", help="OpenMC geometry overlap check")
    p.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    args = p.parse_args()
    if args.batches < 2 or min(args.particles, args.seed, args.threads) < 1:
        p.error("Use two or more batches and positive particles, seed and threads")
    args.output.mkdir(exist_ok=True, parents=True)
    args.directory = Path(tempfile.mkdtemp(prefix="gd_", dir=args.output.resolve()))
    print(args.directory, flush=True)
    for i, name in enumerate(args.cases):
        run(args, name, i)


if __name__ == "__main__":
    main()
