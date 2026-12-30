"""Notebook tables and plots. Saved cases use only CSV files and the saved helium fit."""

from dataclasses import asdict
from io import BytesIO
import json

from IPython.display import Image, display
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

from experiment import ARCHIVE, BED, FIT, MASSES, ORIGINALS, validate

INK, BLUE = "#17344b", "#087f81"
COLORS = [INK, BLUE, "#bf641c", "#6251a3", "#387834", "#ab4265"]
OXIDE, QUARTZ, HELIUM = "#106f74", "#d59b4d", "#e5f0f5"
LABELS = dict(bed="Packed bed", shelves="Shelves", washers="Washers", rings="Rings")


def label(name):
    return LABELS.get(name, name.replace("_", " ").capitalize())


def show(fig, path=None):
    """Show the same figure inline and, for new simulations, on disk."""
    image = BytesIO()
    fig.savefig(image, format="png", dpi=145, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if path is not None:
        path.write_bytes(image.getvalue())
    display(Image(data=image.getvalue(), width=930))


def preview(settings, designs, path=None):
    """Plot the actual section boundaries passed to transport, using one physical scale."""
    validate(settings, designs)
    ncols = min(5, len(designs))
    nrows = (len(designs) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 4.9*nrows), squeeze=False,
                             sharey=True, layout="constrained")
    for ax in axes.flat:
        ax.set_visible(False)
    for i, design in enumerate(designs):
        ax = axes.flat[i]
        ax.set_visible(True)
        parts, zones = design.load(settings).sections()
        ax.add_patch(Rectangle((-3.5, -10.5), 7, 21, facecolor=QUARTZ))
        ax.add_patch(Rectangle((-3, -10), 6, 20, facecolor=HELIUM))
        for regions, color in ((parts, QUARTZ), (zones, OXIDE)):
            for _, a, b, lo, hi in regions:
                for x in (a, -b):
                    ax.add_patch(Rectangle((10*x, 10*lo), 10*(b-a), 10*(hi-lo),
                                           facecolor=color, linewidth=0))
        title = label(design.name)
        ax.set_title(f"{title}\n{design.layers} layer{'s' if design.layers > 1 else ''} · {len(zones)} zones",
                     color=INK, fontsize=10, pad=8)
        ax.set(xlim=(-4, 4), ylim=(-11, 11), xticks=[-3, 0, 3], yticks=[-10, -5, 0, 5, 10],
               xlabel="x (mm)", aspect="equal")
        if i % ncols == 0:
            ax.set_ylabel("Height z (mm)")
        ax.spines[:].set_visible(False)
        ax.tick_params(labelsize=8, length=2, colors=INK)
    handles = [Patch(color=c, label=s) for c, s in
               [(OXIDE, "Gd₂O₃"), (QUARTZ, "Quartz"), (HELIUM, "Helium")]]
    fig.legend(handles=handles, ncol=3, loc="outside lower center", frameon=False)
    fig.suptitle(f"Axial sections   /   {settings.mass_mg:g} mg oxide at {settings.density:g} g/cm³",
                 color=INK, fontweight="bold", fontsize=13)
    if path is None:
        show(fig)
    else:
        fig.savefig(path, dpi=145, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def table(frame, formats=None):
    style = frame.style.hide(axis="index").format(formats or {}, na_rep="—")
    style.set_table_styles([
        {"selector": "th", "props": f"background:{INK};color:white;padding:7px;text-align:right"},
        {"selector": "td", "props": "padding:7px;text-align:right"},
        {"selector": "tr:nth-child(odd) td", "props": "background:#edf4f6;color:#17344b"},
        {"selector": "td:first-child", "props": "font-weight:600;text-align:left"},
    ])
    display({"text/plain": frame.to_string(index=False), "text/html": style.to_html()}, raw=True)


def helium_table(rows, tolerance):
    data = pd.DataFrame(rows)
    data["group"] = ["Thermal", "Epithermal", "Fast", "Above 1 MeV"]
    data["passed"] = data["passed"].map({True: "Pass", False: "Check"})
    data.columns = ["Band", "Energy", "Target", "Flux", "1 SE", "Error", f"±{tolerance:g}%"]
    table(data, {"Target": "{:.3e}", "Flux": "{:.4e}", "1 SE": "{:.2e}", "Error": "{:+.2f}%"})


def archive_selection(settings):
    """Never substitute the nearest stored case for a new set of inputs."""
    if (settings.mass_mg not in MASSES or
            (settings.assay == "enrichment97" and settings.mass_mg != 100)):
        raise ValueError("No saved case for this mass and assay. Select a saved pair or run new transport.")
    if (settings.density, settings.radial, settings.initial, settings.particles, settings.seed,
        settings.helium_seed, settings.helium_particles) != (
            2, 2, 10_000, 250, None, FIT["validation_seed"], FIT["particles_per_batch"]):
        raise ValueError("Saved cases use the original density, mesh, histories and seeds. "
                         "Reset those controls or turn on new transport.")
    return list(ORIGINALS[1:])


def results(settings, designs, run=None):
    """Combine each target with its matched bed and preserve the published paired errors."""
    validate(settings, designs)
    if not designs or designs[0] != BED:
        raise ValueError("Start with the unchanged packed bed.")
    names = [g.name for g in designs]
    if run is None:
        archive_selection(settings)
        if any(g not in ORIGINALS for g in designs):
            raise ValueError("A custom design needs a new simulation.")
    elif run.settings != settings:
        raise ValueError("Settings changed. Start again at the helium check.")

    if run is not None:
        for design in designs:
            path = run.path / design.name / "design.json"
            if json.loads(path.read_text()) != asdict(design):
                raise ValueError(f"{design.name} changed. Re-run under a new name.")

    def read(key):
        required = names[1:] if key == "gains" else names
        if run is None:
            df = pd.read_csv(ARCHIVE / f"{key}.csv")
        else:
            df = pd.concat([pd.read_csv(run.path / name / f"{key}.csv") for name in required])
        matches = df.oxide_mg.eq(settings.mass_mg) & df.assay.eq(settings.assay)
        subset = df[matches & df.geometry.isin(required)].copy()
        if set(subset.geometry) != set(required):
            raise ValueError(f"Missing matched {key} data for {required}.")
        return subset

    metrics = read("metrics").set_index("geometry").loc[names].copy()
    history = read("intervals")
    np.testing.assert_allclose(metrics.initial_gd160_mg, metrics.initial_gd160_mg.iloc[0], rtol=1e-10)
    if len(names) > 1:
        metrics = metrics.join(read("gains").drop(columns=["assay", "oxide_mg"]).set_index("geometry"))
        for suffix in ["eoi", "24h"]:
            values = metrics[f"coupled_{suffix}_GBq"]
            expected = 100 * (values / values.loc["bed"] - 1)
            np.testing.assert_allclose(metrics[f"coupled_{suffix}_pct"].iloc[1:], expected.iloc[1:],
                                       atol=1e-9)
            metrics.loc["bed", f"coupled_{suffix}_pct"] = 0
    for when in ("eoi", "after24"):
        metrics[f"{when}_tb_per_million"] = 1e6 * metrics[f"{when}_tb_per_initial_gd160"]

    return metrics, history


def activities(m):
    """Report shutdown and cooled inventories using the same initial Gd-160 denominator."""
    frame = pd.DataFrame({"Design": [label(x) for x in m.index]})
    for t, heading in (("eoi", "EOI (GBq)"), ("24h", "+24 h (GBq)")):
        frame[heading] = [f"{x:.3f} ± {s:.3f}" for x, s in
                          zip(m[f"coupled_{t}_GBq"], m[f"coupled_{t}_se_GBq"])]
    frame["Captures / 10⁶"] = m.gd160_captured_per_million.to_numpy()
    frame["Tb at EOI / 10⁶"] = m.eoi_tb_per_million.to_numpy()
    frame["Tb at +24 h / 10⁶"] = m.after24_tb_per_million.to_numpy()
    frame["GBq/mg at +24 h"] = m.after24_GBq_per_mg.to_numpy()
    table(frame, {c: "{:.2f}" for c in frame.columns[3:6]} | {"GBq/mg at +24 h": "{:.4f}"})


def gains(m):
    rows = []
    for name, row in m.iloc[1:].iterrows():
        low, high = row.coupled_24h_low95, row.coupled_24h_high95
        rows.append({"Design": label(name), "EOI gain": f"{row.coupled_eoi_pct:+.2f}%",
                     "+24 h gain": f"{row.coupled_24h_pct:+.2f}%",
                     "95% interval at +24 h": f"{low:+.2f}% to {high:+.2f}%",
                     "Capture RSE": f"{row.captured_gd160_rse_pct:.2f}%",
                     "Worst zone RSE": f"{row.max_zone_rse_pct:.2f}%"})
    table(pd.DataFrame(rows))


def comparison(m, history, path=None):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, max(3.7, 0.55*len(m))),
                                      width_ratios=(1.35, 1), layout="constrained")
    for i, name in enumerate(m.index):
        curve = history[history.geometry == name].sort_values("end_h")
        color = COLORS[i % len(COLORS)]
        left.plot([0, *curve.end_h], [0, *curve.after24_GBq], label=label(name),
                  color=color, lw=2 if i else 2.5)
        if i:
            row = m.loc[name]
            right.errorbar(row.coupled_24h_pct, i, xerr=1.96*row.coupled_24h_se_pp,
                           fmt="o", capsize=4, color=color, markersize=7, linewidth=2)
    left.set(xlabel="Irradiation time (h)", ylabel="Tb-161 after 24 h cooling (GBq)",
             xlim=(0, 168), xticks=range(0, 169, 24), ylim=(0, None))
    left.legend(frameon=False, fontsize=9, loc="upper left")
    left.set_title("Activity if irradiation stopped here", loc="left", color=INK, fontsize=12)
    right.axvline(0, color=INK, linewidth=1)
    right.axvline(10, linestyle="--", color="#8798a4", linewidth=1)
    right.set(yticks=range(1, len(m)), yticklabels=[label(n) for n in m.index[1:]],
              ylim=(len(m)-0.4, 0.4), xlabel="Change from packed bed (%)")
    right.set_title("Cooled gain at 168 h  ·  95% intervals", loc="left", color=INK, fontsize=12)
    for ax in (left, right):
        ax.grid(axis="x" if ax is right else "y", color="#d8e2e7", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bccbd3")
        ax.tick_params(length=0, pad=6, colors=INK, labelsize=9)
    show(fig, path)
