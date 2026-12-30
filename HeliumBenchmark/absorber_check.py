"""Coarse feedback experiment for the two strongest Gd absorbers only.

Use one homogeneous inventory and retain capture daughters. This is a
sensitivity check, not a converged spatial depletion model.
"""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.linalg import expm

from check_helium import DEFAULT_FIT, HERE
from step5_transport import run, GD_WT


def updated_gd(prev, seconds, scale):
    """One-way Gd154 -> ... -> Gd158, with Gd158 retained as the final product."""
    n = np.array([prev["atoms"][key] for key in GD_WT])
    rates = np.asarray(prev["tallies"]["bed_capture"]["mean"]) * prev["rate_per_s"] * scale
    matrix = np.zeros((len(n), len(n)))
    for i in range(4):
        matrix[i, i] = -rates[i] / n[i]
        matrix[i + 1, i] = rates[i] / n[i]
    new = expm(matrix * seconds) @ n
    np.testing.assert_allclose(n.sum(), new.sum(), rtol=1e-12)
    return dict(zip(GD_WT, new.tolist()))


def replace_gd(model, result, atoms):
    """Hold oxygen, Gd160, volume and the number of Gd atoms fixed in transport."""
    mat = model.materials[-1]
    densities = mat.get_nuclide_atom_densities()
    for key in list(densities):
        mat.remove_nuclide(key)
    mat.set_density("sum")
    for key, density in densities.items():
        if key in atoms:
            density = atoms[key] * 1e-24 / result["volume_cm3"]
        mat.add_nuclide(key, density)
    result["atoms"] = atoms
    result["initial_oxide_mg"] = result.pop("oxide_mg_modeled")
    result["feedback"] = True
    np.testing.assert_allclose(
        [mat.get_nuclide_atom_densities()[k] for k in atoms],
        np.array(list(atoms.values())) * 1.0e-24 / result["volume_cm3"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, default=HERE.parent.parent / "he_runs")
    p.add_argument(
        "--steps",
        type=float,
        nargs="+",
        default=[24.0, 96.0],
        help="hours after start at which transport is refreshed",
    )
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=68001)
    p.add_argument("--particles", type=int, default=10000)
    p.add_argument("--fit", type=Path, default=DEFAULT_FIT)
    args = p.parse_args()
    args.batches = 50
    args.debug = False
    args.output.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="absorber_", dir=args.output.resolve()))
    print(work, flush=True)
    for i, path in enumerate(args.initial):
        prev = json.loads(path.read_text())
        if (
            prev["fit_sha256"] != hashlib.sha256(args.fit.read_bytes()).hexdigest()
            or not json.loads(args.fit.read_text())["fast_tail_used_in_fit"]
            or prev.get("feedback")
        ):
            raise ValueError("Use a fresh fixed four-interval transport result")
        initial_seed = prev["seed"]
        start = 0.0
        for j, hour in enumerate(args.steps):
            if not start < hour < prev["conditions"]["hours"]:
                raise ValueError("Update times must increase and precede EOI")
            next_atoms = updated_gd(prev, (hour - start) * 3600, 1.0)

            def update(model, result):
                replace_gd(model, result, next_atoms)
                result.update(hour=hour, initial_seed=initial_seed, update_hours=args.steps)

            args.directory = work / f"hour_{hour:g}"
            prev = run(args, prev["case"], i * len(args.steps) + j, update=update)
            start = hour


if __name__ == "__main__":
    main()
