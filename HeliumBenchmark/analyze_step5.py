"""Normalize the H5/3 tallies and write reproducible Step 5 benchmark tables."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import openmc
from scipy.linalg import expm_frechet

from buildup import Chain, evolve, verify
from check_helium import RESULTS
from step5_transport import GD_WT
from he_h53_benchmark import REFERENCE_VOLUME_CM3, GROUP_NAMES


def write_csv(output, name, rows):
    if rows:
        with (output / name).open("w", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


def combined(group, tally):
    """History-weighted mean and SE from independent, differently sized runs."""
    counts = np.array([g["batches"] * g["particles"] for g in group])
    weights = counts / counts.sum()
    scores = [g["tallies"][tally] for g in group]
    mean = weights @ np.array([s["mean"] for s in scores])
    std = np.sqrt(weights**2 @ np.array([s["sd"] for s in scores]) ** 2)
    return mean, std


def tally_tables(group, identity, captures, fluxes):
    result = group[0]
    rate, atoms = result["rate_per_s"], result["atoms"]
    volume = result["volume_cm3"]
    for label, regions in [("bed", ["whole"]), ("zones", result["region_order"])]:
        n = len(regions)
        means, errors = combined(group, label + "_capture")
        for i, region in enumerate(regions):
            for j, iso in enumerate(GD_WT):
                idx = i * len(GD_WT) + j
                value, std = means[idx] * rate, errors[idx] * rate
                captures.append(
                    dict(
                        **identity,
                        region=region,
                        isotope=iso,
                        atoms=atoms[iso] / n,
                        per_source=means[idx],
                        captures_s=value,
                        mc_sd_s=std,
                        mc_rse_pct=100 * std / value,
                        per_atom_s=value * n / atoms[iso],
                    )
                )
        phi, sd = combined(group, label + "_flux")
        for i, region in enumerate(regions):
            for j, energy in enumerate(GROUP_NAMES):
                idx = i * len(GROUP_NAMES) + j
                fluxes.append(
                    dict(
                        **identity,
                        region=region,
                        group=energy,
                        volume_cm3=volume / n,
                        flux_n_cm2_s=phi[idx] * rate * n / volume,
                        mc_sd=sd[idx] * rate * n / volume,
                    )
                )
    phi, sd = combined(group, "reference_group_flux")
    for i, energy in enumerate(GROUP_NAMES):
        fluxes.append(
            dict(
                **identity,
                region="water_reference",
                group=energy,
                volume_cm3=REFERENCE_VOLUME_CM3,
                flux_n_cm2_s=phi[i] * rate / REFERENCE_VOLUME_CM3,
                mc_sd=sd[i] * rate / REFERENCE_VOLUME_CM3,
            )
        )


def metrics(chain, result, k, se, scenario, scale, reference):
    d = result["conditions"]
    # Geometry is based on oxide mass and assay. Apply the per-atom rate
    # to the separately reported Gd160 inventory for the production comparison.
    mg = d["gd160_mg"] or result["gd160_mg_modeled"]
    n0 = result["atoms"]["Gd160"] * mg / result["gd160_mg_modeled"]
    t = d["hours"] * 3600
    _, c = chain.rates
    end = evolve(chain, k * scale, t)
    cool = evolve(chain, k * scale, t, 86400)
    activity = end[2] * c * n0 / 1e9
    hi, lo = (evolve(chain, scale * (k + x * se), t)[2] for x in (1, -1))
    err = 100 * (activity / d["reported_gbq"] - 1) if d["reported_gbq"] else None
    return dict(
        scenario=scenario,
        assumed_reference_MW=reference,
        power_factor=scale,
        oxide_mg=d["oxide_mg"],
        gd160_mg_from_assay=result["gd160_mg_modeled"],
        gd160_mg_used=mg,
        gd160_initial_atoms=n0,
        hours=d["hours"],
        mean_MW=d["power_mw"],
        initial_gd160_captures_s=k * n0 * scale,
        gd160_captures=end[4] * n0,
        capture_fraction=end[4],
        gd161_eoi_atoms=end[1] * n0,
        tb161_eoi_atoms=end[2] * n0,
        tb161_per_initial_gd160=end[2],
        tb161_eoi_GBq=activity,
        mc_sd_GBq=(hi - lo) * 0.5 * c * n0 / 1e9,
        dissolved_target_eoi_GBq=d["reported_gbq"],
        error_pct=err,
        within_20pct=(abs(err) <= 20 if err is not None else None),
        tb161_24h_GBq=cool[2] * c * n0 / 1e9,
    )


def feedback_check(series, chain):
    """Propagate the Gd160 chain over successive constant-rate intervals.

    Transport in this auxiliary test only updates Gd154..158. Use the actual
    starting seed to avoid silently changing the first predictor interval.
    """
    series = sorted(series, key=lambda d: d.get("hour", 0.0))
    initial = series[0]
    d = initial["conditions"]
    n0 = initial["atoms"]["Gd160"] * d["gd160_mg"] / initial["gd160_mg_modeled"]
    end = np.array([1.0, 0.0, 0.0])
    rows = []
    covariance = np.zeros((3, 3))
    for g, stop in zip(series, [s["hour"] for s in series[1:]] + [d["hours"]]):
        start = g.get("hour", 0.0)
        if stop <= start:
            raise ValueError("Non-increasing feedback times")
        k = g["tallies"]["bed_capture"]["mean"][-1] * g["rate_per_s"] / g["atoms"]["Gd160"]
        t = (stop - start) * 3600
        # Linearized MC uncertainty due to independent Gd160 rate tallies,
        # conditional on the realized absorber compositions and calibrated field.
        se = g["tallies"]["bed_capture"]["sd"][-1] * g["rate_per_s"] / g["atoms"]["Gd160"]
        fresh = evolve(chain, k, t)[:3] * end[0]
        b, c = chain.rates
        old_gd = end[1] * np.exp(-b * t)
        old_tb = end[2] * np.exp(-c * t) + end[1] * b / (b - c) * (np.exp(-c * t) - np.exp(-b * t))
        matrix = np.array([[-k, 0.0, 0.0], [k, -b, 0.0], [0.0, b, -c]])
        delta = np.array([[-se, 0.0, 0.0], [se, 0.0, 0.0], [0.0, 0.0, 0.0]])
        transfer, derivative = expm_frechet(matrix * t, delta * t)
        change = derivative @ end
        covariance = transfer @ covariance @ transfer.T + np.outer(change, change)
        prior = end
        end = fresh + [0.0, old_gd, old_tb]
        np.testing.assert_allclose(end, transfer @ prior, rtol=1e-9)
        rows.append(
            dict(
                case=initial["case"],
                intervals=len(series),
                seed=g["seed"],
                start_h=start,
                end_h=stop,
                gd155_fraction_start=g["atoms"]["Gd155"] / initial["atoms"]["Gd155"],
                gd157_fraction_start=g["atoms"]["Gd157"] / initial["atoms"]["Gd157"],
                thermal_flux_start=g["tallies"]["bed_flux"]["mean"][0]
                * g["rate_per_s"]
                / g["volume_cm3"],
                k160_s=k,
                k160_rse_pct=100
                * g["tallies"]["bed_capture"]["sd"][-1]
                / g["tallies"]["bed_capture"]["mean"][-1],
                tb161_GBq_at_end=end[2] * n0 * c / 1e9,
                conditional_mc_sd_GBq=np.sqrt(covariance[2, 2]) * n0 * c / 1e9,
                tb161_per_initial_gd160=end[2],
                eoi_error_pct=100 * (end[2] * n0 * c / 1e9 / d["reported_gbq"] - 1)
                if stop == d["hours"]
                else None,
            )
        )
    return rows


def analyze(files, output, chain_file, reference):
    output.mkdir(parents=True, exist_ok=True)
    chain = Chain.from_xml(chain_file)
    groups, feedback, seen = defaultdict(list), defaultdict(list), {}
    activity, checks, captures, fluxes, diagnostics, inputs, updates = ([] for _ in range(7))
    energy_captures = []
    for filename in sorted(files):
        g = json.loads(filename.read_text())
        if g["seed"] in seen:
            raise ValueError("Duplicate transport seed, check for overlapping runs")
        if g["nuclides"] != list(GD_WT):
            raise ValueError("Nuclide order changed")
        seen[g["seed"]] = g
        if g.get("feedback"):
            feedback[g["initial_seed"], tuple(g.get("update_hours", []))].append(g)
        else:
            groups[g["fit"], g["case"]].append(g)
        cap = g["tallies"]["bed_capture"]
        inputs.append(
            dict(
                case=g["case"],
                fit=g["fit"],
                seed=g["seed"],
                hour=g.get("hour", 0.0),
                histories=g["particles"] * g["batches"],
                gd160_s=cap["mean"][-1] * g["rate_per_s"],
                mc_sd_s=cap["sd"][-1] * g["rate_per_s"],
                source_n_s=g["rate_per_s"],
            )
        )
    for (fit, case), group in sorted(groups.items()):
        g = group[0]
        for key in ("fit_sha256", "conditions", "xs", "openmc_version", "region_order", "atoms"):
            if any(x[key] != g[key] for x in group):
                raise ValueError("Incompatible replicate data: " + key)
        identity = dict(
            case=case, fit=fit, histories=sum(x["particles"] * x["batches"] for x in group)
        )
        tally_tables(group, identity, captures, fluxes)
        group_mean, group_sd = combined(group, "gd160_groups")
        for j, energy in enumerate(GROUP_NAMES):
            energy_captures.append(
                dict(
                    **identity,
                    group=energy,
                    gd160_captures_s=group_mean[j] * g["rate_per_s"],
                    mc_sd_s=group_sd[j] * g["rate_per_s"],
                    percent_of_gd160_captures=100 * group_mean[j] / sum(group_mean),
                )
            )
        means, errors = combined(group, "bed_capture")
        rates, sd = means * g["rate_per_s"], errors * g["rate_per_s"]
        k, se = rates[-1] / g["atoms"]["Gd160"], sd[-1] / g["atoms"]["Gd160"]
        t = g["conditions"]["hours"] * 3600
        fold = None
        if case == "dilute":
            fold = (
                combined(group, "sigma_phi")[0].item()
                * g["rate_per_s"]
                * 1e-24
                * g["atoms"]["Gd160"]
                / g["volume_cm3"]
            )
        diagnostics.append(
            dict(
                **identity,
                direct_gd160_s=rates[-1],
                gd160_rse_pct=100 * se / k,
                folded_gd160_s=fold,
                direct_vs_fold_pct=100 * (rates[-1] / fold - 1) if fold else None,
                gd155_157_capture_share_pct=100 * (rates[1] + rates[3]) / rates.sum(),
                initial_rate_times_t_over_N155=rates[1] * t / g["atoms"]["Gd155"],
                initial_rate_times_t_over_N157=rates[3] * t / g["atoms"]["Gd157"],
            )
        )
        if case == "dilute":
            continue
        for row in verify(chain, k, t):
            checks.append(dict(**identity, **row))
        scenarios = [("table8_as_given", 1.0, None)]
        if g["conditions"]["power_mw"]:
            scenarios.append(
                ("assumed_reference", g["conditions"]["power_mw"] / reference, reference)
            )
        for name, scale, mw in scenarios:
            values = metrics(chain, g, k, se, name, scale, mw)
            activity.append(dict(**identity, **values))
            print(
                case,
                fit,
                name,
                f"{values['tb161_eoi_GBq']:.3f} +/- {values['mc_sd_GBq']:.3f} GBq",
                "error %",
                values["error_pct"],
            )
    for (seed, hours), series in sorted(feedback.items()):
        if hours and sorted(g["hour"] for g in series) != list(hours):
            raise ValueError("Missing feedback transport record")
        if any(
            g["case"] != seen[seed]["case"] or g["fit_sha256"] != seen[seed]["fit_sha256"]
            for g in series
        ):
            raise ValueError("Feedback case or source mismatch")
        updates.extend(feedback_check([seen[seed], *series], chain))
    comparisons = []
    for row in activity:
        if (
            row["scenario"] != "table8_as_given"
            or row["fit"] != "helium_fit.json"
            or not row["dissolved_target_eoi_GBq"]
        ):
            continue
        case = row["case"]
        power = next(
            r
            for r in activity
            if r["case"] == case and r["fit"] == row["fit"] and r["scenario"] == "assumed_reference"
        )
        endpoints = {
            r["intervals"]: r
            for r in updates
            if r["case"] == case and r["eoi_error_pct"] is not None
        }
        coarse, fine = endpoints.get(3), endpoints.get(6)
        change = None
        if coarse and fine:
            change = 100 * (fine["tb161_GBq_at_end"] / coarse["tb161_GBq_at_end"] - 1)
        comparisons.append(
            dict(
                case=case,
                reported_GBq=row["dissolved_target_eoi_GBq"],
                initial_composition_GBq=row["tb161_eoi_GBq"],
                initial_error_pct=row["error_pct"],
                initial_mc_sd_GBq=row["mc_sd_GBq"],
                assumed_reference_mw=reference,
                power_scaled_initial_GBq=power["tb161_eoi_GBq"],
                feedback_3_intervals_GBq=coarse["tb161_GBq_at_end"] if coarse else None,
                feedback_6_intervals_GBq=fine["tb161_GBq_at_end"] if fine else None,
                feedback_6_error_pct=fine["eoi_error_pct"] if fine else None,
                change_3_to_6_pct=change,
                change_below_2pct=abs(change) < 2 if change is not None else None,
            )
        )
    for name, rows in [
        ("comparison", comparisons),
        ("activity", activity),
        ("transport_runs", inputs),
        ("capture_by_region", captures),
        ("flux_by_region", fluxes),
        ("gd160_by_energy", energy_captures),
        ("diagnostics", diagnostics),
        ("decay_checks", checks),
        ("absorber_check", updates),
    ]:
        write_csv(output, name + ".csv", rows)
    meta = dict(
        chain_file=chain_file.name,
        chain_sha256=hashlib.sha256(chain_file.read_bytes()).hexdigest(),
        half_lives_s=vars(chain),
        max_decay_check_error_pct=max(row["error_pct"] for row in checks),
        reference_power_confirmed=False,
        conditional_reference_mw=reference,
    )
    (output / "checks.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        nargs="+",
        type=Path,
        default=[RESULTS / "transport"],
        help="Directories containing transport.json files or individual transport JSONs",
    )
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--chain", type=Path, default=openmc.config.get("chain_file"))
    parser.add_argument(
        "--reference-mw",
        type=float,
        default=10.0,
        help="Hypothetical Table 8 power for the separate power sensitivity",
    )
    args = parser.parse_args()
    if not args.chain or not 0 < args.reference_mw < np.inf:
        parser.error("Provide a chain XML and a finite positive reference scenario")
    files = []
    for path in args.input:
        if path.is_dir():
            files.extend(
                path.rglob("transport.json")
                if path.resolve() != (RESULTS / "transport").resolve()
                else path.glob("*.json")
            )
        else:
            files.append(path)
    if not files:
        parser.error("No transport records")
    analyze(files, args.output, args.chain, args.reference_mw)
