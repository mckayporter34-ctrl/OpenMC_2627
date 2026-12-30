"""Geometry and run controls for the H5/3 notebook. No OpenMC import needed to browse."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "HeliumBenchmark"
ARCHIVE = ROOT / "matrix_results"
FIT_PATH = ROOT / "inputs" / "helium_fit.json"
FIT = json.loads(FIT_PATH.read_text())
MASSES = (25, 50, 100, 200)
ASSAYS = ("reference", "reduced", "enrichment97")
CAVITY_RADIUS = 0.30  # cm
CAVITY_HALF_HEIGHT = 1.0  # cm


def positive_integer(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


@dataclass(frozen=True)
class Settings:
    """Use the same material, mesh resolution and histories throughout one comparison."""

    mass_mg: float = 100
    assay: str = "reference"
    density: float = 2.0
    radial: int = 2
    threads: int = 4
    seed: int | None = None
    initial: int = 10_000
    particles: int = 250
    helium_seed: int = FIT["validation_seed"]
    helium_particles: int = FIT["particles_per_batch"]
    tolerance_pct: float = FIT["tolerance_pct"]

    def __post_init__(self):
        if self.assay not in ASSAYS:
            raise ValueError(f"Choose an assay from {ASSAYS}.")
        for name in ("mass_mg", "density", "tolerance_pct"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        for name in ("radial", "threads", "initial", "particles", "helium_seed", "helium_particles"):
            positive_integer(name, getattr(self, name))
        if self.seed is not None:
            positive_integer("seed", self.seed)

    @property
    def first_seed(self):
        if self.seed is not None:
            return self.seed
        # Reproduce the four primary seed ranges. Other masses get a separate range.
        index = MASSES.index(self.mass_mg) if self.mass_mg in MASSES else len(MASSES)
        return 240001 + 1000 * index

    @property
    def histories(self):
        return 20 * (self.initial + 15 * self.particles + 32 * 3 * self.particles)


@dataclass(frozen=True)
class Geometry:
    """A centered stack of equal-mass cylindrical or annular layers. Inputs are mm."""

    name: str
    layers: int = 1
    outer_mm: float = 2.5
    inner_mm: float = 0.0
    gap_mm: float = 2.0
    support_mm: float = 0.10
    spacers: bool = False
    offset_mm: float = 0.0

    def __post_init__(self):
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", self.name):
            raise ValueError("Start the name with a lowercase letter. Use a–z, 0–9, _ or - (max 48).")
        positive_integer("layers", self.layers)
        dims = (self.inner_mm, self.outer_mm, self.gap_mm, self.support_mm, self.offset_mm)
        if not all(math.isfinite(x) for x in dims):
            raise ValueError(f"{self.name} has a non-finite dimension.")
        if not 0 <= self.inner_mm < self.outer_mm <= 10 * CAVITY_RADIUS:
            raise ValueError("Radii must satisfy 0 ≤ inner_mm < outer_mm ≤ 3.")
        if min(self.support_mm, self.gap_mm) < 0:
            raise ValueError("Support thickness and gap cannot be negative.")
        if type(self.spacers) is not bool or (self.spacers and self.outer_mm >= 3):
            raise ValueError("Use True or False for spacers. Spacers require outer_mm below 3.")

    def load(self, settings):
        """Bind one design to the common mass and density for the transport engine."""
        return Layout(self, settings.mass_mg, settings.density, settings.radial)


@dataclass(frozen=True)
class Layout:
    """Adapter for the existing matrix transport and analysis routines, in cm."""

    design: Geometry
    mg: float
    density: float
    radial: int

    @property
    def shape(self):
        return self.design.name

    @property
    def support(self):
        return self.design.support_mm / 10

    def sections(self):
        """Return (quartz parts, equal-volume powder zones) as (name, r0, r1, z0, z1)."""
        g = self.design
        inner, outer, gap = g.inner_mm / 10, g.outer_mm / 10, g.gap_mm / 10
        volume = self.mg / 1000 / self.density
        h = volume / (g.layers * np.pi * (outer**2 - inner**2))
        pitch = h + self.support + gap
        disk_edge = CAVITY_RADIUS if g.spacers else outer
        # A continuous bed has four axial scoring slices. Other stacks use one per layer.
        slices = 4 if g.layers == 1 else 1
        radii = np.sqrt(np.linspace(inner**2, outer**2, self.radial + 1))
        parts, zones = [], []
        for i in range(g.layers):
            lo = (i - (g.layers - 1) / 2) * pitch - h / 2 + g.offset_mm / 10
            hi = lo + h
            if self.support:
                parts.append((f"disk{i+1}", inner, disk_edge, lo - self.support, lo))
            if g.spacers:
                parts.append((f"spacer{i+1}", outer, disk_edge, lo, hi + gap))
            z = np.linspace(lo, hi, slices + 1)
            for j, (bottom, top) in enumerate(zip(z, z[1:])):
                for k, (a, b) in enumerate(zip(radii, radii[1:])):
                    zones.append((f"z{i+j+1}_r{k+1}", a, b, bottom, top))

        regions = parts + zones
        for i, (name, a, b, lo, hi) in enumerate(regions):
            if not (0 <= a < b <= CAVITY_RADIUS and -CAVITY_HALF_HEIGHT < lo < hi < CAVITY_HALF_HEIGHT):
                raise ValueError(f"{g.name} / {name} exceeds the 6 mm × 20 mm cavity. "
                                 "Check mass, radii, gaps, supports and offset.")
            if min(round(b, 13) - round(a, 13), round(hi, 13) - round(lo, 13)) <= 0:
                raise ValueError(f"{g.name} / {name} is too thin to resolve.")
            for other, r0, r1, z0, z1 in regions[:i]:
                if min(b, r1) - max(a, r0) > 1e-11 and min(hi, z1) - max(lo, z0) > 1e-11:
                    raise ValueError(f"{g.name} has overlapping regions {other} and {name}.")
        volumes = [math.pi * (b*b - a*a) * (hi-lo) for _, a, b, lo, hi in zones]
        np.testing.assert_allclose(volumes, volume / len(zones), rtol=1e-11)
        return parts, zones


BED = Geometry("bed")
SHELVES = Geometry("shelves", layers=4)
WASHERS = Geometry("washers", layers=4, spacers=True)
RINGS = Geometry("rings", layers=4, inner_mm=1.25)
ORIGINALS = (BED, SHELVES, WASHERS, RINGS)


def validate(settings, designs):
    """Check every insert before spending histories on any of them."""
    names = set()
    for design in designs:
        if design.name in names or design.name == "helium":
            raise ValueError(f"Duplicate or reserved name '{design.name}'. Choose a unique name.")
        if design.name in {d.name for d in ORIGINALS} and design not in ORIGINALS:
            raise ValueError(f"Use a new name for a modified {design.name} design.")
        names.add(design.name)
        design.load(settings).sections()


def helium_rows(settings, flux=None, errors=None):
    """Format the saved validation or a newly tallied blank against the same targets."""
    bands = ("0–0.5 eV", "0.5 eV–100 keV", "100 keV–20 MeV", "1–20 MeV")
    rows = []
    for i, (key, band) in enumerate(zip(FIT["tally_group_order"], bands)):
        ref = FIT["flux_comparison"][key]
        value = ref["validation"] if flux is None else float(flux[i])
        se = ref["validation_std_dev"] if errors is None else float(errors[i])
        diff = 100 * (value / ref["target"] - 1)
        rows.append(dict(group=key, energy=band, target=ref["target"], flux=value,
                         se=se, error_pct=diff, passed=abs(diff) <= settings.tolerance_pct))
    return rows


class Experiment:
    """One blank, one bed and any number of designs under the same conditions."""

    def __init__(self, settings, output=HERE / "runs"):
        self.settings = settings
        output = Path(output).expanduser().resolve()
        output.mkdir(exist_ok=True, parents=True)
        self.path = Path(tempfile.mkdtemp(prefix=f"{settings.assay}_{settings.mass_mg:g}mg_", dir=output))
        (self.path / "settings.json").write_text(json.dumps(asdict(settings), indent=2))
        print(f"New run in {self.path}")

    @classmethod
    def open(cls, path):
        """Reopen a prior run to view results or add a uniquely named test."""
        run = cls.__new__(cls)
        run.path = Path(path).expanduser().resolve(strict=True)
        run.settings = Settings(**json.loads((run.path / "settings.json").read_text()))
        return run

    def _run(self, name):
        # A child process isolates OpenMC's global state from the Jupyter kernel.
        command = [sys.executable, "-u", str(HERE / "runner.py"), str(self.path), name]
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True) as proc:
            try:
                for line in proc.stdout:
                    print(line.rstrip(), flush=True)
            except BaseException:
                proc.terminate()
                raise
            if proc.wait():
                raise RuntimeError(f"{name} failed. See the output above and the files in {self.path}.")

    def helium(self):
        (self.path / "helium").mkdir()
        self._run("helium")
        return json.loads((self.path / "helium" / "check.json").read_text())["rows"]

    def simulate(self, design):
        validate(self.settings, [design] if design == BED else [BED, design])
        check = self.path / "helium" / "check.json"
        if not check.exists() or not all(row["passed"] for row in json.loads(check.read_text())["rows"]):
            raise RuntimeError("Run the helium check and resolve any failed energy bands first.")
        if design != BED and not (self.path / "bed" / "metrics.csv").is_file():
            raise RuntimeError("Run the matched packed bed first.")
        folder = self.path / design.name
        if folder.exists():
            if ((folder / "metrics.csv").exists() and
                    json.loads((folder / "design.json").read_text()) == asdict(design)):
                print(f"Reusing completed {design.name} in this run.")
                return folder
            raise FileExistsError(f"{design.name} is incomplete or changed. Use a new name or start a new run.")
        folder.mkdir()
        (folder / "design.json").write_text(json.dumps(asdict(design), indent=2))
        self._run(design.name)
        return folder
