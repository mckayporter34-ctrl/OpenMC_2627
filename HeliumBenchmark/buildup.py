"""Three-link Bateman calculation and independent checks. Time is in seconds."""

from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET

import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class Chain:
    gd161_half_s: float
    tb161_half_s: float

    @property
    def rates(self):
        return math.log(2) / self.gd161_half_s, math.log(2) / self.tb161_half_s

    @classmethod
    def from_xml(cls, path):
        root = ET.parse(path).getroot()
        gd = root.find("nuclide[@name='Gd160']")
        if gd.find("reaction[@type='(n,gamma)']").get("target") != "Gd161":
            raise ValueError("Unexpected capture chain")
        values = []
        for name, daughter in (("Gd161", "Tb161"), ("Tb161", "Dy161")):
            nuclide = root.find(f"nuclide[@name='{name}']")
            mode = nuclide.find(f"decay[@target='{daughter}']")
            if mode is None or float(mode.get("branching_ratio")) != 1:
                raise ValueError(f"Expected a unit branch from {name} to {daughter}")
            values.append(float(nuclide.get("half_life")))
        return cls(*values)


def evolve(chain, k, duration, cooling=0.0, *, constant=False):
    """Inventory per initial Gd160 atom. The fifth row integrates captures.

    k is initial captures/s/atom. In the test-only constant-feed limit the
    first entry is a fixed source, otherwise it is the remaining Gd160.
    """
    if min(k, duration, cooling) < 0:
        raise ValueError("Rate and times must be nonnegative")
    b, c = chain.rates
    matrix = np.array(
        [
            [0 if constant else -k, 0.0, 0.0, 0.0, 0.0],
            [k, -b, 0.0, 0.0, 0.0],
            [0.0, b, -c, 0.0, 0.0],
            [0.0, 0.0, c, 0.0, 0.0],
            [k, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    end = expm(matrix * duration)[:, 0]
    if cooling:
        matrix[:, 0] = 0.0
        end = expm(matrix * cooling) @ end
    return end


def convolution(a, b, seconds):
    """Integral of exp(-a*t) exp(-b*(seconds-t)) dt from 0 to seconds."""
    if a == b:
        return seconds * math.exp(-a * seconds)
    return math.exp(-min(a, b) * seconds) * (-math.expm1(-abs(b - a) * seconds)) / abs(b - a)


def analytic(chain, k, t, cooling=0.0, *, constant=False):
    """Closed forms for cumulative captures, Gd161 and Tb161 per initial atom."""
    b, c = chain.rates
    a = 0.0 if constant else k
    captures = k * t if constant else -math.expm1(-k * t)
    gd = k * convolution(a, b, t)
    tb = k * b / (b - a) * (convolution(a, c, t) - convolution(b, c, t))
    return np.array(
        [
            captures,
            gd * math.exp(-b * cooling),
            tb * math.exp(-c * cooling) + b * gd * convolution(b, c, cooling),
        ]
    )


def verify(chain, k, t):
    """Compare integration to analytic EOI and cooling, including continued ingrowth."""
    rows = []
    for constant in (False, True):
        for duration, cooling in ((t, 0.0), (t, 300.0), (t, 86400.0), (219.6, 0.0)):
            inventory = evolve(chain, k, duration, cooling, constant=constant)
            reference = analytic(chain, k, duration, cooling, constant=constant)
            actual = inventory[[4, 1, 2]]
            np.testing.assert_allclose(actual, reference, rtol=1e-8, atol=1e-28)
            np.testing.assert_allclose(inventory[1:4].sum(), inventory[4], rtol=1e-8)
            if not constant:
                np.testing.assert_allclose(inventory[:4].sum(), 1.0, atol=1e-12, rtol=0)
            for label, x, y in zip(("captures", "Gd161", "Tb161"), actual, reference):
                err = 100 * abs(x / y - 1) if y else 0.0
                rows.append(
                    dict(
                        feed="constant" if constant else "depleting_Gd160",
                        irradiation_s=duration,
                        cooling_s=cooling,
                        quantity=label,
                        matrix_per_atom=x,
                        analytic_per_atom=y,
                        error_pct=err,
                    )
                )
    return rows
