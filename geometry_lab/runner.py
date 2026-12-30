"""Run one OpenMC job in a fresh process. Use Experiment from the notebook."""

from contextlib import chdir
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

# The fixed-source solver runs in parallel. Keep the small matrix solves single-threaded.
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
from experiment import BED, FIT, FIT_PATH, ROOT, Geometry, Settings, helium_rows

sys.path.insert(0, str(ROOT))
import numpy as np

try:
    import openmc
    import openmc.lib as lib
except (ImportError, OSError) as exc:
    raise SystemExit("Select a kernel with OpenMC 0.15.3 and its shared library. " + str(exc))

import check_helium
import he_h53_benchmark as he
import matrix_analysis as analysis
import matrix_transport as transport
from analyze_step5 import write_csv


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def inputs():
    """Record the files actually used and flag departures from the original study."""
    archived = read(ROOT / "inputs" / "settings.json")
    info = dict(version=openmc.__version__, fit=transport.digest(FIT_PATH))
    if info["version"] != FIT["openmc_version"] or info["fit"] != archived["fit"]:
        raise ValueError("Use OpenMC 0.15.3 and the original 10 cm helium fit.")
    # An existing checkout can also contain the original fit with a machine-specific path.
    # The loaded transport and the helium check must use identical physics.
    if transport.digest(transport.DEFAULT_FIT) not in (archived["fit"], archived["original_fit_sha256"]):
        raise ValueError("The loaded-target source differs from the notebook calibration.")
    for key, config in [("xs", "cross_sections"), ("chain", "chain_file")]:
        path = openmc.config.get(config)
        if path is None or not Path(path).is_file():
            raise FileNotFoundError(f"Set OPENMC_{config.upper()} to a readable XML file. See README.md.")
        openmc.config[config] = Path(path).resolve()
        info[key] = transport.digest(openmc.config[config])
        if info[key] != archived[key]:
            print(f"WARNING — {config} differs from the archived file. Check the data release.")
    if transport.chain_data()[2] != archived["audit"]:
        raise ValueError("The decay chain or reaction links differ. Use chain_endfb71_sfr.xml.")
    return info


def blank(folder, settings, files):
    """Replay the independent mixed-source validation with the original fitted weights."""
    fit, spectra, weights = check_helium.read_source(FIT_PATH)
    model = he.build_model(openmc.config["cross_sections"], fit["water_radius_cm"],
                           fit["batches"], settings.helium_particles)
    # Prefer the executable alongside this kernel to avoid an unrelated OpenMC on PATH.
    exe = Path(sys.executable).with_name("openmc")
    args = SimpleNamespace(surface_points=fit["surface_points"], source_radius_cm=fit["source_radius_cm"],
                           threads=settings.threads, geometry_debug=False, verbose=False,
                           openmc_exec=str(exe) if exe.exists() else "openmc")
    mean, se = he.run_case(model, spectra, weights, settings.helium_seed, folder, args)
    rows = helium_rows(settings, mean * transport.RATE, se * transport.RATE)
    write_csv(folder, "flux.csv", rows)
    save(folder / "check.json", dict(rows=rows, inputs=files, settings=asdict(settings),
                                     source_per_s=transport.RATE, batches=fit["batches"]))



def irradiate(folder, layout, settings, files):
    """Run the original 48-step schedule with the same per-zone transport and depletion."""
    times = transport.TIMES
    model, cells = transport.build(layout, max(settings.initial, 3 * settings.particles))
    atoms, oxygen = transport.fresh(layout, settings.assay)
    records = []
    raw = folder / "raw"
    raw.mkdir()
    print(f"{layout.shape} · {len(cells)} powder zones · {settings.histories:,} histories")
    with chdir(folder):
        model.export_to_model_xml()
        with lib.run_in_memory(args=["-s", str(settings.threads)], output=False):
            for j, hours in enumerate(np.diff(times)):
                # The first block serves as the fresh-rate screen and depletion step 1.
                particles = settings.initial if j == 0 else settings.particles * (1 if j < 16 else 3)
                seed = settings.first_seed + j
                effective = transport.install(cells, atoms, oxygen)
                scores = transport.run_block(model, cells, seed, particles, raw, j)
                scores.update(atoms=atoms, effective=effective, seed=seed, particles=particles)
                records.append(scores)
                rates = scores["reactions"].mean(axis=0) * transport.RATE / effective[:, :, None]
                atoms = transport.advance(atoms, rates, hours * 3600)
                if j in (0, 15, 31, 47):
                    print(f"  {j+1:2d}/48 intervals complete at {times[j+1]:g} h")

    data = {key: np.stack([r[key] for r in records]) for key in records[0]}
    data.update(final=atoms, oxygen=oxygen)
    np.savez_compressed(raw / "scores.npz", **data)
    meta = dict(layout=asdict(layout), assay=settings.assay, weights=transport.ASSAYS[settings.assay],
                seed=settings.first_seed, batches=model.settings.batches, nsteps=len(records),
                histories=int(data["particles"].sum()) * model.settings.batches,
                times_h=times.tolist(), inputs=files, settings=asdict(settings), rate=transport.RATE)
    save(raw / "run.json", meta)


def analyze(folder, design, settings, files):
    """Audit the saved statepoints and reproduce the published metrics and sensitivities."""
    raw = folder / "raw"
    meta = read(raw / "run.json")
    layout = design.load(settings)
    if (meta["layout"] != asdict(layout) or meta["settings"] != asdict(settings)
            or meta["inputs"] != files or meta["histories"] != settings.histories
            or meta["times_h"] != transport.TIMES.tolist()):
        raise ValueError(f"Configuration mismatch in {folder}")
    with np.load(raw / "scores.npz") as archive:
        data = dict(archive)
    np.testing.assert_array_equal(data["seed"], settings.first_seed + np.arange(48))
    expected = [settings.initial] + [settings.particles] * 15 + [3 * settings.particles] * 32
    np.testing.assert_array_equal(data["particles"], expected)
    initial, oxygen = transport.fresh(layout, settings.assay)
    np.testing.assert_allclose(data["atoms"][0], initial)
    np.testing.assert_allclose(data["oxygen"], oxygen)
    analysis.audit_statepoints(raw, data, layout, meta)

    tables = {key: [] for key in ("cases", "sections", "inventory", "intervals", "spatial", "metrics")}
    record = analysis.case_rows(meta, layout, data, tables)
    # The original matrix assumes every segmented insert has four layers and
    # exports sections only once for all assays. A notebook run has one assay.
    parts, zones = layout.sections()
    summary = tables["cases"][0]
    summary["sections"] = design.layers
    summary["powder_per_section_mm"] = (zones[0][4] - zones[0][3]) * 10 * (4 if design.layers == 1 else 1)
    if not tables["sections"]:
        for s in parts + zones:
            label, a, b, lo, hi = s
            tables["sections"].append(dict(oxide_mg=layout.mg, geometry=layout.shape, region=label,
                                           material="oxide" if label.startswith("z") else "quartz",
                                           inner_mm=10*a, outer_mm=10*b, bottom_mm=10*lo,
                                           top_mm=10*hi, volume_cm3=transport.cylinder_volume(s)))
    return record, tables


def loaded(root, name, settings, files):
    check = read(root / "helium" / "check.json")
    if (check["settings"] != asdict(settings) or check["inputs"] != files
            or not all(r["passed"] for r in check["rows"])):
        raise ValueError("A passing helium run with identical inputs is required.")
    folder = root / name
    design = Geometry(**read(folder / "design.json"))
    if design.name != name or (name == "bed" and design != BED):
        raise ValueError("Inconsistent design name or altered packed bed.")
    if design != BED:
        bed, _ = analyze(root / "bed", BED, settings, files)
    irradiate(folder, design.load(settings), settings, files)
    record, tables = analyze(folder, design, settings, files)
    if design == BED:
        for row in record["profile"]:
            row["gain_24h_pct"] = 0.0
    else:
        np.testing.assert_allclose(record["metrics"]["initial_gd160_mg"],
                                   bed["metrics"]["initial_gd160_mg"], rtol=1e-10)
        gain = analysis.paired(record, bed)
        tables["gains"] = [dict(**record["key"], **gain,
                                point_above_10pct=gain["coupled_24h_pct"] > 10,
                                lower_bound_above_zero=gain["coupled_24h_low95"] > 0,
                                lower_bound_above_10pct=gain["coupled_24h_low95"] > 10)]
        for row, ref in zip(record["profile"], bed["profile"]):
            row["gain_24h_pct"] = 100 * (row["after24_GBq"] / ref["after24_GBq"] - 1)
    for key, rows in tables.items():
        write_csv(folder, key + ".csv", rows)
    m = record["metrics"]
    print(f"  Tb-161 after cooling = {m['coupled_24h_GBq']:.3f} ± {m['coupled_24h_se_GBq']:.3f} GBq")


if __name__ == "__main__":
    root, name = Path(sys.argv[1]).resolve(), sys.argv[2]
    cfg = Settings(**read(root / "settings.json"))
    files = inputs()
    if name == "helium":
        blank(root / name, cfg, files)
    else:
        loaded(root, name, cfg, files)
