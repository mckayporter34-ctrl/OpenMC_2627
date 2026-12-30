"""Steps 6 and 7. Local H5/3 transport with separate depletion in every powder zone."""

import argparse
from contextlib import chdir
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np
import openmc
import openmc.lib as lib
from scipy.linalg import expm

import he_h53_benchmark as he
from check_helium import DEFAULT_FIT, HERE, source
from refine_81 import digest
from step5_transport import GD_WT

SHAPES = ("bed", "shelves", "washers", "rings")
MASSES = (25, 50, 100, 200)
ASSAYS = {
    "reference": GD_WT,
    "reduced": dict(GD_WT, Gd155=0.018, Gd157=0.025, Gd158=1.387),
    "enrichment97": dict(GD_WT, Gd160=97.2, Gd158=2.0),
}
GD = tuple(GD_WT)
XS_NAMES = GD + ("Tb159", "Tb160", "Dy160", "Dy161")
NAMES = XS_NAMES + ("Gd159", "Gd161", "Tb161", "Dy162", "other")
REACTIONS = ("(n,gamma)", "(n,2n)", "(n,3n)", "(n,p)", "(n,a)")
INDEX = {name: i for i, name in enumerate(NAMES)}
N = len(NAMES)
TRACE = 1e-27  # atom/b-cm, only to keep cross sections loaded for future daughters
BATCHES = 20
FIT = json.loads(DEFAULT_FIT.read_text())
RATE = FIT["total_source_rate_per_s"]
TIMES = np.r_[np.linspace(0, 24, 17), np.linspace(24, 96, 17)[1:], np.linspace(96, 168, 17)[1:]]


@dataclass(frozen=True)
class Layout:
    shape: str
    mg: int
    density: float = 2.0
    support: float = 0.01
    radial: int = 2

    def sections(self):
        """Dimensions in cm. Support disks sit directly below the powder."""
        outer = he.TARGET_RADIUS_CM
        inner = outer / 2 if self.shape == "rings" else 0.0
        n = 1 if self.shape == "bed" else 4
        volume = self.mg / 1000 / self.density
        h = volume / (n * np.pi * (outer**2 - inner**2))
        pitch = h + self.support + 0.20
        # Same active stack centre for all geometries. Retain Step 5 bed placement.
        parts, zones = [], []
        for j in range(n):
            lo = (j - (n - 1) / 2) * pitch - h / 2
            hi = lo + h
            ro = he.CAPSULE_INNER_RADIUS_CM if self.shape == "washers" else outer
            if self.support:
                parts.append((f"disk{j + 1}", inner, ro, lo - self.support, lo))
            if self.shape == "washers":
                parts.append((f"spacer{j + 1}", outer, ro, lo, hi + 0.20))
            z = np.linspace(lo, hi, 5 if n == 1 else 2)
            radii = np.sqrt(np.linspace(inner**2, outer**2, self.radial + 1))
            for k, (bottom, top) in enumerate(zip(z, z[1:])):
                for m, (a, b) in enumerate(zip(radii, radii[1:])):
                    zones.append((f"z{j + k + 1}_r{m + 1}", a, b, bottom, top))
        for _, a, b, lo, hi in parts + zones:
            if not (0 <= a < b <= 0.30 and -1 < lo < hi < 1):
                raise ValueError("Insert crosses capsule wall")
        for j, (_, a, b, lo, hi) in enumerate(parts + zones):
            for _, aa, bb, ll, hh in (parts + zones)[:j]:
                if min(hi, hh) - max(lo, ll) > 1e-11 and min(b, bb) - max(a, aa) > 1e-11:
                    raise ValueError("Insert overlap")
        np.testing.assert_allclose(
            [cylinder_volume(s) for s in zones], volume / len(zones), rtol=1e-11
        )
        return parts, zones


def cylinder_volume(s):
    _, a, b, lo, hi = s
    return math.pi * (b * b - a * a) * (hi - lo)


def fresh(layout, assay):
    """Return actual initial atom counts per zone, including oxygen separately."""
    weights = ASSAYS[assay]
    np.testing.assert_allclose(sum(weights.values()), 100)
    mol = np.array([weights[x] / openmc.data.atomic_mass(x) for x in GD])
    oxygen = 1.5 * mol.sum()
    factor = layout.mg * 1e-3 / (100 + oxygen * openmc.data.atomic_weight("O"))
    zones = len(layout.sections()[1])
    atoms = np.zeros((zones, N))
    atoms[:, : len(GD)] = mol * factor * openmc.data.AVOGADRO / zones
    return atoms, oxygen * factor * openmc.data.AVOGADRO / zones


def build(layout, particles, batches=BATCHES):
    openmc.reset_auto_ids()
    model = he.build_model(
        openmc.config["cross_sections"],
        FIT["water_radius_cm"],
        batches,
        particles,
        include_support=False,
    )
    model.settings.source, _ = source(DEFAULT_FIT)
    model.settings.verbosity = 1
    model.settings.seed = 201000
    root = model.geometry.root_universe
    blank = model.geometry.get_cells_by_name("Helium blank")[0]
    blank.name = "Helium headspace"
    silica = model.materials[0]
    planes = {}
    cylinders = {
        0.3: next(
            s for s in blank.region.get_surfaces().values() if isinstance(s, openmc.ZCylinder)
        )
    }

    def radial(r):
        key = round(r, 13)
        if key not in cylinders:
            cylinders[key] = openmc.ZCylinder(r=key)
        return cylinders[key]

    def plane(z):
        key = round(z, 13)
        if key not in planes:
            planes[key] = openmc.ZPlane(z0=key)
        return planes[key]

    def add(section, fill):
        label, ri, ro, lo, hi = section
        region = -radial(ro) & +plane(lo) & -plane(hi)
        if ri:
            region &= +radial(ri)
        cell = openmc.Cell(name=label, region=region, fill=fill)
        cell.volume = cylinder_volume(section)
        root.add_cell(cell)
        blank.region &= ~region
        for r in (ri + (ro - ri) * 0.2, ri + (ro - ri) * 0.8):
            if model.geometry.find((r, 0, (lo + hi) / 2))[-1] != cell:
                raise ValueError(f"Incorrect fill {label}")
        return cell

    parts, zones = layout.sections()
    for s in parts:
        add(s, silica)
    atoms, oxy = fresh(layout, "reference")
    cells = []
    for j, s in enumerate(zones):
        vol = cylinder_volume(s)
        mat = openmc.Material(name=s[0])
        mat.set_density("sum")
        for x in XS_NAMES:
            mat.add_nuclide(x, max(atoms[j, INDEX[x]] * 1e-24 / vol, TRACE))
        mat.add_element("O", oxy * 1e-24 / vol)
        mat.volume = vol
        model.materials.append(mat)
        cells.append(add(s, mat))
    filt = openmc.CellFilter(cells)
    energy = model.tallies[0].filters[1]
    for name, filters, nuclides, scores in [
        ("reactions", [filt], XS_NAMES, REACTIONS),
        ("flux", [filt, energy], [], ["flux"]),
        ("gd160_energy", [filt, energy], ["Gd160"], ["(n,gamma)"]),
    ]:
        t = openmc.Tally(name=name)
        t.filters = filters
        t.nuclides = list(nuclides)
        t.scores = list(scores)
        t.estimator = "tracklength"
        model.tallies.append(t)
    return model, cells


@lru_cache(None)
def chain_data():
    root = ET.parse(openmc.config["chain_file"])
    decay = np.zeros((N, N))
    links = np.zeros((len(XS_NAMES), len(REACTIONS)), dtype=int)
    audit = {}
    for name in NAMES[:-1]:
        entry = root.find(f"nuclide[@name='{name}']")
        i = INDEX[name]
        audit[name] = dict(
            half_s=entry.get("half_life"),
            in_transport=name in XS_NAMES,
            reactions={r.get("type"): r.get("target") for r in entry.findall("reaction")},
        )
        if entry.get("half_life"):
            lam = math.log(2) / float(entry.get("half_life"))
            decay[i, i] = -lam
            for branch in entry.findall("decay"):
                decay[INDEX[branch.get("target")], i] += lam * float(branch.get("branching_ratio"))
        if name in XS_NAMES:
            for k, mt in enumerate(REACTIONS):
                daughter = audit[name]["reactions"][mt]
                links[i, k] = INDEX.get(daughter, INDEX["other"])
    np.testing.assert_allclose(decay.sum(axis=0), 0, atol=1e-14)
    return decay, links, audit


def operator(rates):
    """Regional rate matrices. Transfers beyond the tracked chain go to 'other'."""
    decay, links, _ = chain_data()
    matrix = np.broadcast_to(decay, (len(rates), N, N)).copy()
    for i, targets in enumerate(links):
        matrix[:, i, i] -= rates[:, i].sum(axis=1)
        for k, target in enumerate(targets):
            matrix[:, target, i] += rates[:, i, k]
    return matrix


def advance(atoms, rates, seconds):
    mats = operator(rates)
    out = (expm(mats * seconds) @ atoms[..., None])[..., 0]
    np.testing.assert_allclose(out.sum(axis=1), atoms.sum(axis=1), rtol=1e-10)
    if np.min(out) < -1e-10:
        raise ValueError("Negative population")
    return np.maximum(out, 0)


def install(cells, atoms, oxygen):
    actual = atoms[:, : len(XS_NAMES)].copy()
    for j, cell in enumerate(cells):
        mat = lib.materials[cell.fill.id]
        base = cell.fill.get_nuclide_atom_densities()
        factor = 1e-24 / cell.volume
        density = {x: max(atoms[j, INDEX[x]] * factor, TRACE) for x in XS_NAMES}
        actual[j] = [density[x] / factor for x in XS_NAMES]
        o_total = sum(v for x, v in base.items() if x.startswith("O"))
        density.update(
            {x: oxygen * factor * v / o_total for x, v in base.items() if x.startswith("O")}
        )
        names = list(mat.nuclides)
        values = np.array([density[x] for x in names])
        mat.set_densities(names, values)
        np.testing.assert_allclose(mat.densities, values, rtol=1e-10)
    return actual


def run_block(model, cells, seed, particles, folder, step, midpoint=None):
    lib.hard_reset()
    lib.settings.seed = seed
    lib.settings.particles = particles
    lib.simulation_init()
    tallies = {t.name: lib.tallies[t.id] for t in model.tallies}
    groups = {
        "reactions": (len(cells), len(XS_NAMES), len(REACTIONS)),
        "flux": (len(cells), 3),
        "gd160_energy": (len(cells), 3),
        "reference_group_flux": (3,),
    }
    cum = {x: [] for x in groups}
    for _ in lib.iter_batches():
        for x in groups:
            cum[x].append(tallies[x].results[..., 1].copy().reshape(groups[x]))
        if midpoint is not None and len(cum["reactions"]) == model.settings.batches // 2:
            # Half-step refinement uses the exact same neutron histories.
            # Apply the updated compositions between completed OpenMC batches.
            midpoint(cum["reactions"][-1] / len(cum["reactions"]))
    lib.simulation_finalize()
    result = {}
    for name, shape in groups.items():
        raw = np.diff(cum[name], axis=0, prepend=np.zeros((1, *shape)))
        if len(raw) != model.settings.batches:
            raise ValueError("Wrong batch count")
        np.testing.assert_allclose(
            raw.mean(axis=0), tallies[name].mean.reshape(shape), rtol=1e-9, atol=1e-32
        )
        result[name] = raw
    np.testing.assert_allclose(
        result["gd160_energy"].sum(axis=-1),
        result["reactions"][:, :, INDEX["Gd160"], 0],
        rtol=1e-8,
        atol=1e-18,
    )
    Path(f"statepoint.{model.settings.batches}.h5").rename(folder / f"step{step:02}.h5")
    return result


def irradiate(model, cells, layout, assay, folder, args):
    folder.mkdir()
    atoms, oxy = fresh(layout, assay)
    initial = atoms.copy()
    # Use matching histories within every geometry comparison. The first
    # (fresh) block is also the frozen-composition transport screen.
    seed0 = args.seed + 1000 * MASSES.index(layout.mg)
    base = args.particles
    nsteps = 1 if args.frozen else 48
    start = time.monotonic()
    data = []
    for j in range(nsteps):
        particles = args.initial if j == 0 else base * (1 if j < 16 else 3)
        actual = install(cells, atoms, oxy)
        block = run_block(model, cells, seed0 + j, particles, folder, j)
        rates = block["reactions"].mean(axis=0) * RATE / actual[:, :, None]
        block.update(atoms=atoms, effective=actual, particles=particles, seed=seed0 + j)
        data.append(block)
        atoms = advance(atoms, rates, (TIMES[j + 1] - TIMES[j]) * 3600)
        if j in (0, 15, 31, 47):
            s = block["reactions"][:, :, INDEX["Gd160"], 0].sum(axis=1)
            print(
                layout.shape,
                layout.mg,
                assay,
                j + 1,
                "steps",
                round(time.monotonic() - start, 1),
                "s, Gd160 RSE %",
                round(100 * s.std(ddof=1) / math.sqrt(len(s)) / s.mean(), 2),
                flush=True,
            )
    np.savez_compressed(
        folder / "scores.npz",
        **{k: np.stack([r[k] for r in data]) for k in data[0]},
        final=atoms,
        oxygen=oxy,
    )
    meta = dict(
        layout=asdict(layout),
        assay=assay,
        weights=ASSAYS[assay],
        seed=seed0,
        nsteps=nsteps,
        batches=model.settings.batches,
        initial_gd160=initial[:, INDEX["Gd160"]].sum(),
        histories=sum(r["particles"] * model.settings.batches for r in data),
        elapsed_s=time.monotonic() - start,
    )
    (folder / "run.json").write_text(json.dumps(meta, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE.parent.parent / "he_runs" / "matrix")
    p.add_argument("--mass", type=int, choices=MASSES, nargs="+", default=[200, 100, 50, 25])
    p.add_argument("--shape", choices=SHAPES, nargs="+", default=SHAPES)
    p.add_argument("--assay", choices=ASSAYS, nargs="+")
    p.add_argument("--seed", type=int, default=210001)
    p.add_argument("--initial", type=int, default=10000, help="First interval particles per batch")
    p.add_argument("--particles", type=int, default=250, help="Base particles per later batch")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--radial", type=int, default=2)
    p.add_argument("--density", type=float, default=2.0)
    p.add_argument("--support", type=float, default=0.01)
    p.add_argument("--frozen", action="store_true")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    if (
        min(args.seed, args.initial, args.particles, args.threads, args.radial, args.density) <= 0
        or args.support < 0
    ):
        p.error("Invalid run parameters")
    args.output.mkdir(exist_ok=True, parents=True)
    root = Path(tempfile.mkdtemp(prefix="study_", dir=args.output.resolve()))
    print(root, flush=True)
    meta = dict(
        version=openmc.__version__,
        chain=digest(openmc.config["chain_file"]),
        xs=digest(openmc.config["cross_sections"]),
        fit=digest(DEFAULT_FIT),
        rate=RATE,
        radius=FIT["water_radius_cm"],
        source_cm=FIT["source_radius_cm"],
        isotopes=NAMES,
        reactions=REACTIONS,
        audit=chain_data()[2],
        times_h=TIMES.tolist(),
        args=vars(args),
    )
    (root / "settings.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    for mg in args.mass:
        for shape in args.shape:
            layout = Layout(shape, mg, args.density, args.support, args.radial)
            model, cells = build(layout, max(args.initial, args.particles * 3))
            work = root / f"{shape}_{mg}"
            work.mkdir()
            with chdir(work):
                model.export_to_model_xml()
                flags = ["-s", str(args.threads)] + (["-g"] if args.debug else [])
                with lib.run_in_memory(args=flags, output=args.debug):
                    for assay in args.assay or (list(ASSAYS) if mg == 100 else list(ASSAYS)[:2]):
                        irradiate(model, cells, layout, assay, work / assay, args)
            print("Done", shape, mg, flush=True)


if __name__ == "__main__":
    main()
