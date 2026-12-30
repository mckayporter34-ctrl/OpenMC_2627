"""Audit the Step 6/7 transport records and propagate paired batch uncertainties."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import openmc
from scipy.linalg import expm, expm_frechet

from analyze_step5 import write_csv
from matrix_transport import (
    ASSAYS,
    DEFAULT_FIT,
    GD,
    INDEX,
    Layout,
    MASSES,
    N,
    NAMES,
    RATE,
    REACTIONS,
    SHAPES,
    TIMES,
    XS_NAMES,
    chain_data,
    cylinder_volume,
    digest,
    fresh,
    he,
    operator,
)

G = INDEX["Gd160"]
T = INDEX["Tb161"]
NX = len(XS_NAMES)
NA = openmc.data.AVOGADRO
DAYS = 86400.0
RESULTS = Path(__file__).resolve().parent / "matrix_results"


def se(samples):
    """One standard error, summed over independent transport intervals."""
    return np.sqrt(samples.var(axis=1, ddof=1).sum(axis=0) / samples.shape[1])


def ratio(a, da, b, db):
    """Delta method for a ratio of two estimates using matching batch histories."""
    estimate = 100 * (a / b - 1)
    error = 100 * se(da / b - (a / b) * (db / b))
    return float(estimate), float(error)


def augmented(rates):
    # Integrate the number of captures for each nuclide alongside its population.
    k = len(rates)
    mat = np.zeros((k, N + NX, N + NX))
    mat[:, :N, :N] = operator(rates)
    r = np.arange(NX)
    mat[:, N + r, r] = rates[:, :, 0]
    return mat


def contract(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def propagate(data, times, frozen=False, rate=RATE):
    """Piecewise-constant transport coefficients, with conditional batch sensitivities.

    At each step the per-atom coefficients are held fixed for propagation. For
    the frozen screen, reuse fresh coefficients throughout the entire exposure.
    """
    decay, targets, _ = chain_data()
    cooled = expm(decay * DAYS)
    lam = -decay[T, T]
    n = 1 if frozen else len(times) - 1
    exposure = np.array([times[0], times[-1]]) if frozen else times
    x0 = data["atoms"][0]
    z = len(x0)
    state = np.zeros((z, N + NX))
    state[:, :N] = x0
    rates = data["reactions"][:n] * rate / data["effective"][:n, None, :, :, None]
    history = [state.copy()]
    ops = []
    for j, dt in enumerate(np.diff(exposure) * 3600):
        m = augmented(rates[j].mean(axis=0)) * dt
        p = expm(m)
        ops.append((dt, m, p))
        state = contract(p, state)
        history.append(state.copy())
    history = np.stack(history)
    if not frozen:
        np.testing.assert_allclose(
            history[:, :, :N],
            np.concatenate([data["atoms"], data["final"][None]]),
            rtol=2e-9,
            atol=1.0,
        )
    np.testing.assert_allclose(
        history[:, :, :N].sum(axis=2), np.broadcast_to(x0.sum(axis=1), (n + 1, z)), rtol=2e-10
    )
    eoi = state[:, :N]
    cold = contract(cooled, eoi)
    capture = state[:, N:]
    # For each output y, dy/dA = L_exp(A^T, lambda x^T). Contract the
    # gradient with every batch's deviations, retaining spatial covariance.
    # Use just the population block and the Gd-160 capture integral.
    idx = list(range(N)) + [N + G]

    def gradient(vector):
        adj = np.broadcast_to(vector, (z, N + 1)).copy()
        parts = []
        for step in reversed(range(n)):
            dt, m, p = ops[step]
            a = m[:, idx][:, :, idx]
            s = history[step][:, idx]
            g = (
                expm_frechet(
                    a.transpose(0, 2, 1), adj[:, :, None] * s[:, None, :], compute_expm=False
                )
                * dt
            )
            parents = np.arange(NX)[:, None]
            coeff = g[:, targets, parents] - g[:, parents, parents]
            coeff[:, G, 0] += g[:, N, G]
            dev = rates[step] - rates[step].mean(axis=0)
            parts.append(np.einsum("bzix,zix->bz", dev, coeff))
            adj = contract(p[:, idx][:, :, idx].transpose(0, 2, 1), adj)
        return np.stack(parts[::-1])

    d0 = gradient(np.r_[np.eye(N)[T], 0.0]) * lam / 1e9
    d24 = gradient(np.r_[cooled[T], 0.0]) * lam / 1e9
    dc = gradient(np.eye(N + 1)[N])
    return dict(
        eoi=eoi,
        cold=cold,
        captures=capture,
        a0=lam * eoi[:, T].sum() / 1e9,
        a24=lam * cold[:, T].sum() / 1e9,
        d0=d0.sum(axis=-1),
        d24=d24.sum(axis=-1),
        dc=dc,
        history=history,
        lam=lam,
        cooled=cooled,
    )


def audit_settings(root):
    settings = json.loads((root / "settings.json").read_text())
    for key, path in [
        ("fit", DEFAULT_FIT),
        ("xs", openmc.config["cross_sections"]),
        ("chain", openmc.config["chain_file"]),
    ]:
        if settings[key] != digest(path):
            raise ValueError(f"Changed {key} input in {root}")
    if settings["isotopes"] != list(NAMES) or settings["reactions"] != list(REACTIONS):
        raise ValueError("Unexpected inventory or score order")
    if settings["radius"] != 10.0 or settings["rate"] != RATE or settings["args"]["debug"]:
        raise ValueError("Expected 10 cm calibrated production run")
    return settings


def audit_statepoints(folder, data, layout, meta):
    with h5py.File(folder.parent / "summary.h5") as f:
        surfaces = f["geometry/surfaces"].values()
        radii = [g["coefficients"][()] for g in surfaces if g["boundary_type"][()] == b"vacuum"]
        np.testing.assert_allclose(radii, [[0, 0, 0, meta.get("radius", 10.0)]])
        labels = {g["name"][()].decode() for g in f["geometry/cells"].values() if "name" in g}
        parts, zones = layout.sections()
        if not {s[0] for s in parts + zones} <= labels:
            raise ValueError("Missing insert cell")
    for j, seed in enumerate(data["seed"]):
        with h5py.File(folder / f"step{j:02}.h5") as f:
            if (f["seed"][()], f["n_particles"][()], f["n_realizations"][()]) != (
                seed,
                data["particles"][j],
                meta["batches"],
            ):
                raise ValueError("Statepoint metadata mismatch")
            found = set()
            for k, group in f["tallies"].items():
                if not k.startswith("tally "):
                    continue
                name = group["name"][()].decode()
                if name not in data:
                    continue
                found.add(name)
                if name == "reactions":
                    if (
                        tuple(group["nuclides"].asstr()[:]) != XS_NAMES
                        or tuple(group["score_bins"].asstr()[:]) != REACTIONS
                    ):
                        raise ValueError("Wrong reaction order")
                sample = data[name][j].reshape(meta["batches"], -1)
                actual = group["results"][()].reshape(-1, 2)
                expected = np.stack([sample.sum(axis=0), (sample**2).sum(axis=0)], axis=1)
                np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-65)
            if found != {"reactions", "flux", "gd160_energy", "reference_group_flux"}:
                raise ValueError("Incomplete tally record")


def load_case(folder, settings, audit=True):
    meta = json.loads((folder / "run.json").read_text())
    layout = Layout(**meta["layout"])
    assay = meta["assay"]
    with np.load(folder / "scores.npz") as f:
        data = dict(f)
    n = meta["nsteps"]
    cfg = settings["args"]
    if meta["weights"] != ASSAYS[assay] or layout.shape not in SHAPES:
        raise ValueError("Unknown formulation")
    if data["reactions"].shape != (n, meta["batches"], 4 * layout.radial, NX, len(REACTIONS)):
        raise ValueError("Unexpected record dimensions")
    atoms, oxygen = fresh(layout, assay)
    np.testing.assert_allclose(data["atoms"][0], atoms)
    np.testing.assert_allclose(data["oxygen"], oxygen)
    np.testing.assert_allclose(
        data["gd160_energy"].sum(axis=-1), data["reactions"][:, :, :, G, 0], rtol=1e-8, atol=1e-18
    )
    np.testing.assert_array_equal(data["seed"], np.arange(n) + meta["seed"])
    if n == 48:
        np.testing.assert_array_equal(
            data["particles"],
            [cfg["initial"]] + [cfg["particles"]] * 15 + [3 * cfg["particles"]] * 32,
        )
    if data["particles"].sum() * meta["batches"] != meta["histories"]:
        raise ValueError("History count mismatch")
    if audit:
        audit_statepoints(folder, data, layout, meta)
    return meta, layout, data


def fractions(value):
    total = value[: len(GD)].sum()
    a, b = [100 * value[INDEX[x]] / total for x in ("Gd155", "Gd157")]
    return dict(gd155_pct=a, gd157_pct=b, gd155_157_pct=a + b)


def case_rows(meta, layout, data, outputs, times=TIMES, rate=RATE):
    assay = meta["assay"]
    key = dict(assay=assay, oxide_mg=layout.mg, geometry=layout.shape)
    parts, zones = layout.sections()
    vol = np.array([cylinder_volume(s) for s in zones])
    atoms = data["atoms"][0]
    initial = atoms.sum(axis=0)
    mass = initial[G] * openmc.data.atomic_mass("Gd160") / NA * 1000
    mass_check = (
        (
            sum(initial[INDEX[x]] * openmc.data.atomic_mass(x) for x in GD)
            + data["oxygen"] * len(zones) * openmc.data.atomic_weight("O")
        )
        * 1000
        / NA
    )
    np.testing.assert_allclose(mass_check, layout.mg, rtol=1e-8)
    np.testing.assert_allclose(vol.sum() * layout.density * 1000, layout.mg, rtol=1e-9)
    screen = propagate(data, times, True, rate)
    result = propagate(data, times, False, rate)
    if assay == "reference":
        for s in parts + zones:
            label, inner, outer, bottom, top = s
            outputs["sections"].append(
                dict(
                    oxide_mg=layout.mg,
                    geometry=layout.shape,
                    region=label,
                    material="oxide" if label.startswith("z") else "quartz",
                    inner_mm=inner * 10,
                    outer_mm=outer * 10,
                    bottom_mm=bottom * 10,
                    top_mm=top * 10,
                    volume_cm3=cylinder_volume(s),
                )
            )
    outputs["cases"].append(
        dict(
            **key,
            gd160_mg=mass,
            gd160_atoms=initial[G],
            oxide_check_mg=mass_check,
            density_g_cm3=layout.density,
            volume_cm3=vol.sum(),
            support_cm3=sum(map(cylinder_volume, parts)),
            sections=1 if layout.shape == "bed" else 4,
            inner_radius_mm=zones[0][1] * 10,
            outer_radius_mm=zones[-1][2] * 10,
            powder_per_section_mm=(zones[0][4] - zones[0][3])
            * 10
            * (4 if layout.shape == "bed" else 1),
            support_mm=layout.support * 10,
            assembly_extent_mm=10
            * (max(p[4] for p in parts + zones) - min(p[3] for p in parts + zones)),
            seed_start=int(data["seed"][0]),
            seed_end=int(data["seed"][-1]),
            batches=meta["batches"],
            fresh_histories=int(data["particles"][0]) * meta["batches"],
            histories=meta["histories"],
            **{x + "_wt_pct": w for x, w in meta["weights"].items()},
        )
    )
    # All reported captures are physical counts, with no chemical recovery applied.
    f = data["reactions"][0, :, :, :, 0] * rate
    fresh_total = f.sum(axis=1)
    fresh_rates = fresh_total.mean(axis=0)
    cc = result["captures"]
    total = cc.sum(axis=0)
    cap_err = se(result["dc"].sum(axis=-1))
    z_err = 100 * se(result["dc"]) / cc[:, G]
    d0 = se(result["d0"])
    d24 = se(result["d24"])
    # The frozen screen reuses the fresh block of the depletion calculation.
    df = np.zeros_like(result["d24"])
    df[0] = screen["d24"][0]
    change, change_se = ratio(result["a24"], result["d24"], screen["a24"], df)
    variances = result["d24"].var(axis=1, ddof=1)
    share = 100 * variances / variances.sum()
    check = dict(
        **key,
        initial_gd160_mg=mass,
        fresh_gd160_s=fresh_rates[G],
        fresh_gd160_rse_pct=100 * se(fresh_total[None, :, G]) / fresh_rates[G],
        frozen_eoi_GBq=screen["a0"],
        frozen_eoi_se_GBq=se(screen["d0"]),
        frozen_24h_GBq=screen["a24"],
        frozen_24h_se_GBq=se(screen["d24"]),
        coupled_eoi_GBq=result["a0"],
        coupled_eoi_se_GBq=d0,
        coupled_24h_GBq=result["a24"],
        coupled_24h_se_GBq=d24,
        feedback_24h_pct=change,
        feedback_se_pp=change_se,
        highest_variance_step_start_h=times[np.argmax(share)],
        peak_variance_share_pct=share.max(),
        eoi_GBq_per_mg=result["a0"] / mass,
        after24_GBq_per_mg=result["a24"] / mass,
        eoi_tb_per_initial_gd160=result["eoi"][:, T].sum() / initial[G],
        after24_tb_per_initial_gd160=result["cold"][:, T].sum() / initial[G],
        gd160_captures=total[G],
        gd160_captured_per_million=1e6 * total[G] / initial[G],
        captured_gd160_rse_pct=100 * cap_err / total[G],
        max_zone_rse_pct=max(z_err),
        **{"fresh_" + k: v for k, v in fractions(fresh_rates).items()},
        **{"integrated_" + k: v for k, v in fractions(total).items()},
    )
    outputs["metrics"].append(check)
    for i, x in enumerate(NAMES):
        outputs["inventory"].append(
            dict(
                **key,
                isotope=x,
                initial_atoms=initial[i],
                eoi_atoms=result["eoi"][:, i].sum(),
                after24_atoms=result["cold"][:, i].sum(),
                integrated_captures=total[i] if i < NX else None,
                initial_captures_s=fresh_rates[i] if i < NX else None,
            )
        )
    # Average step-start transport fields over the actual exposure lengths.
    phi = data["flux"] * rate / vol[None, None, :, None]
    weights = np.diff(times) / (times[-1] - times[0])
    phi_mean = np.average(phi.mean(axis=1), axis=0, weights=weights)
    flux_se = se(weights[:, None, None, None] * phi)
    for j, z in enumerate(zones):
        item = dict(
            **key,
            region=z[0],
            r_min_mm=z[1] * 10,
            r_max_mm=z[2] * 10,
            z_min_mm=z[3] * 10,
            z_max_mm=z[4] * 10,
            volume_cm3=vol[j],
            initial_gd160_atoms=atoms[j, G],
            initial_gd160_capture_per_atom_s=f[:, j, G].mean() / atoms[j, G],
            initial_gd160_rse_pct=100 * se(f[None, :, j, G]) / f[:, j, G].mean(),
            gd160_capture_per_atom=cc[j, G] / atoms[j, G],
            gd160_capture_rse_pct=z_err[j],
            **fractions(cc[j]),
        )
        for k, group in enumerate(he.GROUP_NAMES):
            item[group + "_flux_n_cm2_s"] = phi_mean[j, k]
            item[group + "_flux_se"] = flux_se[j, k]
        for k, x in enumerate(GD):
            item[x + "_initial_captures_s"] = f[:, j, k].mean()
            item[x + "_captures"] = cc[j, k]
        outputs["spatial"].append(item)
    hist = result["history"]
    profile = []
    for j, t in enumerate(times[1:]):
        state = hist[j + 1, :, :N].sum(axis=0)
        cold = contract(result["cooled"], state)
        score = data["reactions"][j, :, :, G, 0].sum(axis=1) * rate
        field = data["flux"][j].mean(axis=0).sum(axis=0) * rate / vol.sum()
        groups = data["gd160_energy"][j].sum(axis=1)
        ref = data["reference_group_flux"][j].mean(axis=0) * rate / he.REFERENCE_VOLUME_CM3
        profile.append(
            dict(
                **key,
                step=j + 1,
                seed=data["seed"][j],
                histories=data["particles"][j] * meta["batches"],
                start_h=times[j],
                end_h=t,
                variance_share_24h_pct=share[j],
                reference_thermal_flux=ref[0],
                reference_epithermal_flux=ref[1],
                reference_fast_flux=ref[2],
                **{
                    g + "_gd160_capture_s": groups[:, i].mean() * rate
                    for i, g in enumerate(he.GROUP_NAMES)
                },
                at_shutdown_GBq=state[T] * result["lam"] / 1e9,
                after24_GBq=cold[T] * result["lam"] / 1e9,
                gd155_remaining=state[INDEX["Gd155"]] / initial[INDEX["Gd155"]],
                gd157_remaining=state[INDEX["Gd157"]] / initial[INDEX["Gd157"]],
                gd160_initial_rate_s=score.mean(),
                rate_se=score.std(ddof=1) / np.sqrt(len(score)),
                thermal_flux=field[0],
                epithermal_flux=field[1],
                fast_flux=field[2],
            )
        )
    outputs["intervals"].extend(profile)
    return dict(
        key=key,
        metrics=check,
        screen=screen,
        result=result,
        profile=profile,
        seeds=data["seed"],
        particles=data["particles"],
    )


def paired(a, b):
    np.testing.assert_array_equal(a["seeds"], b["seeds"])
    np.testing.assert_array_equal(a["particles"], b["particles"])
    info = {}
    for label, mode in [("frozen", "screen"), ("coupled", "result")]:
        for hours in ("0", "24"):
            x, y = a[mode], b[mode]
            gain, err = ratio(x["a" + hours], x["d" + hours], y["a" + hours], y["d" + hours])
            name = label + ("_eoi" if hours == "0" else "_24h")
            info[name + "_pct"] = gain
            info[name + "_se_pp"] = err
            info[name + "_low95"] = gain - 1.96 * err
            info[name + "_high95"] = gain + 1.96 * err
    info["feedback_shift_pp"] = info["coupled_24h_pct"] - info["frozen_24h_pct"]
    return info


def compare(records, outputs):
    for (assay, mg, shape), r in records.items():
        m = r["metrics"]
        bed = records[assay, mg, "bed"]
        np.testing.assert_allclose(
            m["initial_gd160_mg"], bed["metrics"]["initial_gd160_mg"], rtol=1e-10
        )
        if shape != "bed":
            comp = paired(r, bed)
            outputs["gains"].append(
                dict(
                    **r["key"],
                    **comp,
                    point_above_10pct=comp["coupled_24h_pct"] > 10,
                    lower_bound_above_zero=comp["coupled_24h_low95"] > 0,
                    lower_bound_above_10pct=comp["coupled_24h_low95"] > 10,
                )
            )
            for p, q in zip(r["profile"], bed["profile"]):
                p["gain_24h_pct"] = 100 * (p["after24_GBq"] / q["after24_GBq"] - 1)
        else:
            for p in r["profile"]:
                p["gain_24h_pct"] = 0.0
        if assay != "reference":
            ref = records["reference", mg, shape]
            norm = m["initial_gd160_mg"] / ref["metrics"]["initial_gd160_mg"]
            outputs["mixtures"].append(
                dict(
                    **r["key"],
                    **paired(r, ref),
                    after24_per_mg_change_pct=100
                    * (r["result"]["a24"] / ref["result"]["a24"] / norm - 1),
                )
            )


def analyze(root, out, partial=False, audit=True):
    settings = audit_settings(root)
    outputs = {
        k: []
        for k in (
            "cases",
            "metrics",
            "inventory",
            "spatial",
            "intervals",
            "gains",
            "mixtures",
            "sections",
        )
    }
    records = {}
    for assay in ASSAYS:
        for mg in MASSES:
            if assay == "enrichment97" and mg != 100:
                continue
            for shape in SHAPES:
                folder = root / f"{shape}_{mg}" / assay
                if partial and not (folder / "run.json").exists():
                    continue
                meta, layout, data = load_case(folder, settings, audit)
                if (meta["assay"], layout.mg, layout.shape) != (assay, mg, shape) or meta[
                    "nsteps"
                ] != 48:
                    raise ValueError(f"Wrong run in {folder}")
                r = case_rows(meta, layout, data, outputs)
                records[assay, mg, shape] = r
                print(
                    assay,
                    mg,
                    shape,
                    "24 h GBq %.3f +/- %.3f" % (r["result"]["a24"], se(r["result"]["d24"])),
                    flush=True,
                )
    compare(records, outputs)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in outputs.items():
        write_csv(out, name + ".csv", rows)
    (out / "settings.json").write_text((root / "settings.json").read_text())
    return outputs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--partial", action="store_true", help="Analyze a running sweep in a separate directory"
    )
    args = p.parse_args()
    analyze(args.root, args.output, partial=args.partial)
