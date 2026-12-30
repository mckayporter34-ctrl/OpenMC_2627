"""OpenMC irradiation of Skálová 1_1 or 8_1, optionally on matched time grids."""

import argparse
from contextlib import chdir
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import openmc
import openmc.lib as lib

from absorber_check import updated_gd
from analyze_step5 import feedback_check
from buildup import Chain
from check_helium import DEFAULT_FIT, HERE, source
from step5_transport import CASES, GD_WT, build

ROOT = DEFAULT_FIT.parent
BASELINE = HERE / "baseline_results"
SLOTS = 48
LEVELS = (3, 6, 12, 24, SLOTS)
# Preserve the original 3-interval breakpoints when bisecting. Allocate
# histories roughly proportional to duration, always with the same seed
# for a given slot across grids. A coarse step pools its constituent slots.
MULTIPLIERS = {"1_1": (1, 3, 2), "8_1": (1, 3, 8)}
DEFAULT_SEEDS = {"1_1": 140001, "8_1": 150001}
DEFAULT_BATCHES = 20
DEFAULT_HISTORIES = 7_680_000


def edges(intervals, case="8_1"):
    if intervals not in LEVELS:
        raise ValueError("Use nested subdivisions of the original three intervals")
    breaks = (0.0, 24.0, 96.0, CASES[case].hours)
    return np.concatenate(
        [np.linspace(a, b, intervals // 3, endpoint=False) for a, b in zip(breaks, breaks[1:])]
        + [[breaks[-1]]]
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score_block(model, folder, seed, particles, batches):
    """Run an independent fixed-source block, retaining batch-level Gd160 scores."""
    lib.hard_reset()
    lib.settings.seed = seed
    lib.settings.particles = particles
    lib.simulation_init()
    tally = {t.name: lib.tallies[t.id] for t in model.tallies}
    cap = tally["bed_capture"]
    cumulative = [0.0]
    for _ in lib.iter_batches():
        cumulative.append(float(cap.results[0, -1, 1]))
    lib.simulation_finalize()
    scores = np.diff(cumulative)
    if cap.num_realizations != batches or len(scores) != batches:
        raise RuntimeError("Tally was not reset between blocks")
    np.testing.assert_allclose(scores.mean(), cap.mean[0, -1], rtol=1e-10)
    np.testing.assert_allclose(scores.std(ddof=1) / np.sqrt(batches), cap.std_dev[0, -1], rtol=1e-7)
    raw = {name: t.mean.ravel().copy() for name, t in tally.items()}
    statepoint = Path(f"statepoint.{batches}.h5")
    dest = folder / f"seed_{seed}.h5"
    statepoint.rename(dest)
    return raw, scores


def run_grid(args, model, fresh, rate, chain, intervals, out):
    times = edges(intervals, args.case)
    per_step = SLOTS // intervals
    folder = out / f"grid_{intervals}"
    folder.mkdir()
    mat = lib.materials[model.materials[-1].id]
    base = model.materials[-1].get_nuclide_atom_densities()
    names = list(mat.nuclides)
    history = []
    for j, hour in enumerate(times[:-1]):
        atoms = (
            fresh["atoms"] if not j else updated_gd(history[-1], (hour - times[j - 1]) * 3600, 1.0)
        )
        densities = [
            atoms[x] * 1e-24 / fresh["volume_cm3"] if x in atoms else base[x] for x in names
        ]
        mat.set_densities(names, densities)
        np.testing.assert_allclose(mat.densities, densities, rtol=1e-11)
        particles = args.particles * MULTIPLIERS[args.case][j * 3 // intervals]
        blocks, batches = [], []
        seed = args.seed + j * per_step
        for offset in range(per_step):
            raw, scores = score_block(model, folder, seed + offset, particles, args.batches)
            blocks.append(raw)
            batches.append(scores)
        tallies = {
            name: {"mean": np.mean([x[name] for x in blocks], axis=0).tolist()}
            for name in blocks[0]
        }
        means = np.asarray(tallies["bed_capture"]["mean"])
        np.testing.assert_allclose(
            means,
            np.reshape(tallies["zones_capture"]["mean"], (6, len(GD_WT))).sum(axis=0),
            rtol=1e-9,
        )
        np.testing.assert_allclose(means[-1], sum(tallies["gd160_groups"]["mean"]), rtol=1e-9)
        # Each block has the same number of histories within an interval.
        batches = np.array(batches)
        se = np.sqrt(batches.var(axis=1, ddof=1).sum() / args.batches) / per_step
        tallies["bed_capture"]["sd"] = [None] * (len(GD_WT) - 1) + [float(se)]
        row = dict(
            **{**fresh, "atoms": atoms},
            case=args.case,
            hour=hour,
            seed=seed,
            blocks=per_step,
            particles=particles,
            batches=args.batches,
            rate_per_s=rate,
            tallies=tallies,
            gd160_batch_scores=batches.tolist(),
        )
        history.append(row)
        print(
            f"{intervals} steps, t={hour:g} h, Gd157 remaining {atoms['Gd157'] / fresh['atoms']['Gd157']:.4f}, Gd160 RSE {se / means[-1]:.2%}",
            flush=True,
        )
        (folder / f"step_{j:02}.json").write_text(json.dumps(row) + "\n")
    eoi = feedback_check(history, chain)[-1]
    print(
        f"{intervals}: {eoi['tb161_GBq_at_end']:.4f} +/- {eoi['conditional_mc_sd_GBq']:.4f} GBq",
        flush=True,
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=MULTIPLIERS, default="8_1")
    p.add_argument("--fit", type=Path, default=DEFAULT_FIT)
    p.add_argument("--output", type=Path, default=HERE.parent.parent / "he_runs" / "boundary10")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batches", type=int, default=DEFAULT_BATCHES)
    p.add_argument(
        "--particles",
        type=int,
        help="Base particles per batch (1_1: 4000, 8_1: 2000), scaled by segment",
    )
    p.add_argument("--seed", type=int, help="First seed (1_1: 140001, 8_1: 150001)")
    p.add_argument("--levels", type=int, choices=LEVELS, nargs="+", default=[SLOTS])
    args = p.parse_args(argv)
    if args.particles is None:
        slots_per_segment = SLOTS // 3
        args.particles = DEFAULT_HISTORIES // (
            DEFAULT_BATCHES * slots_per_segment * sum(MULTIPLIERS[args.case])
        )
    if args.seed is None:
        args.seed = DEFAULT_SEEDS[args.case]
    if min(args.threads, args.particles, args.seed) < 1 or args.batches < 2:
        p.error("Invalid settings")
    if len(set(args.levels)) != len(args.levels):
        p.error("Duplicate time grid")
    return args


def main():
    args = parse_args()
    fit = json.loads(args.fit.read_text())
    if not fit["fast_tail_used_in_fit"] or not fit["validation_within_tolerance"]:
        raise ValueError("Use a four-interval calibration within tolerance")
    if fit["source_radius_cm"] != 1.5:
        raise ValueError("Expected the original 1.5 cm source")
    xs = Path(openmc.config["cross_sections"])
    chain_file = Path(openmc.config["chain_file"])
    chain = Chain.from_xml(chain_file)
    openmc.reset_auto_ids()
    model, data = build(
        args.case,
        xs,
        args.particles * max(MULTIPLIERS[args.case]),
        args.batches,
        water_cm=fit["water_radius_cm"],
    )
    model.settings.source, rate = source(args.fit)
    model.settings.verbosity = 1
    model.settings.seed = args.seed
    args.output.mkdir(exist_ok=True, parents=True)
    prefix = "refine" + args.case.replace("_", "") + "_"
    out = Path(tempfile.mkdtemp(prefix=prefix, dir=args.output.resolve()))
    print(out, flush=True)
    meta = dict(
        case=args.case,
        hours=CASES[args.case].hours,
        segment_multipliers=MULTIPLIERS[args.case],
        water_cm=fit["water_radius_cm"],
        source_cm=fit["source_radius_cm"],
        fit_sha256=digest(args.fit),
        chain_sha256=digest(chain_file),
        xs_index_sha256=digest(xs),
        openmc_version=openmc.__version__,
        seed=args.seed,
        batches=args.batches,
        base_particles=args.particles,
        levels=args.levels,
        threads=args.threads,
        source_n_s=rate,
        half_lives_s=vars(chain),
    )
    (out / "settings.json").write_text(json.dumps(meta, indent=2) + "\n")
    with chdir(out):
        model.export_to_model_xml()
        with lib.run_in_memory(args=["-s", str(args.threads)], output=False):
            for count in args.levels:
                run_grid(args, model, data, rate, chain, count, out)


if __name__ == "__main__":
    main()
