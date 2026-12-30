"""Perturb one geometric or angular assumption at a time with the He fit frozen."""

import argparse
import csv
import json
from pathlib import Path
import tempfile

import numpy as np
import openmc
import he_h53_benchmark as he

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "step5_results"  # archived 5 cm study
# Keep the original calibration hash for archived runs. Fresh clones use the portable copy.
DEFAULT_FIT = HERE / "boundary10_results" / "helium_fit.json"
if not DEFAULT_FIT.is_file():
    DEFAULT_FIT = HERE / "inputs" / "helium_fit.json"
GROUPS = (*he.GROUP_NAMES, "above_1_mev")


def read_source(path):
    fit = json.loads(path.read_text())
    names, spectra = he.energy_spectra(not fit["fast_tail_used_in_fit"])
    if list(names) != fit["source_group_order"] or fit["openmc_version"] != openmc.__version__:
        raise ValueError("Source order or OpenMC version differs from calibration")
    weights = [fit["source_birth_probabilities"][k] for k in names]
    np.testing.assert_allclose(sum(weights), 1.0)
    np.testing.assert_allclose(
        [fit["flux_comparison"][k]["target"] for k in GROUPS],
        [*he.TARGET_FLUX, he.TARGET_TAIL_FLUX],
    )
    return fit, spectra, weights


def source(path, radius=None, uniform=False):
    fit, spectra, weights = read_source(path)
    sources = he.surface_sources(
        spectra, weights, fit["surface_points"], radius or fit["source_radius_cm"]
    )
    if uniform:
        for s in sources:
            s.angle.mu = openmc.stats.Uniform(0.0, 1.0)
    return sources, fit["total_source_rate_per_s"]


def test_helium(args):
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    work = Path(tempfile.mkdtemp(prefix="he_sensitivity_", dir=out.resolve()))
    print(work, flush=True)
    fit, _, _ = read_source(args.fit)
    water, radius = fit["water_radius_cm"], fit["source_radius_cm"]
    # Compare to the same blank at the same total emission, without refitting.
    cases = [
        ("control", water, radius, False),
        *((f"water_{w:g}", w, radius, False) for w in (5.0, 7.5, 10.0, 15.0) if w != water),
        ("source_1.25", water, 1.25, False),
        ("source_2", water, 2.0, False),
        ("uniform_inward_mu", water, radius, True),
    ]
    with (work / "sensitivity.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "case",
                "water_cm",
                "source_cm",
                "seed",
                "histories",
                "group",
                "flux_n_cm2_s",
                "mc_sd",
                "change_vs_control_pct",
                "change_at_fixed_inward_current_density_pct",
                "error_vs_table8_pct",
            ]
        )
        for i, (name, w, r, uniform) in enumerate(cases):
            openmc.reset_auto_ids()
            model = he.build_model(openmc.config["cross_sections"], w, 50, args.particles)
            model.settings.source, rate = source(args.fit, r, uniform)
            model.settings.seed = seed = 41001 + i
            statepoint = model.run(cwd=work / name, threads=args.threads, output=False)
            with openmc.StatePoint(statepoint, autolink=False) as sp:
                main = sp.get_tally(name="reference_group_flux")
                tail = sp.get_tally(name="reference_above_1_mev")
                scale = rate / he.REFERENCE_VOLUME_CM3
                phi = np.r_[main.mean.ravel(), tail.mean.item()] * scale
                sd = np.r_[main.std_dev.ravel(), tail.std_dev.item()] * scale
            if i == 0:
                control = phi.copy()
            changes = 100 * (phi / control - 1)
            # A radius change also changes source area. Give the alternative
            # constant incident current density comparison by linear scaling.
            area_changes = 100 * (phi / control * (r / radius) ** 2 - 1)
            errors = 100 * (phi / np.r_[he.TARGET_FLUX, he.TARGET_TAIL_FLUX] - 1)
            for row in zip(GROUPS, phi, sd, changes, area_changes, errors):
                writer.writerow([name, w, r, seed, 50 * args.particles, *row])
            f.flush()
            print(name, "change (%)", changes.round(2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, default=DEFAULT_FIT)
    parser.add_argument("--output", type=Path, default=HERE.parent.parent / "he_runs")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--particles", type=int, default=10000, help="per batch")
    test_helium(parser.parse_args())
