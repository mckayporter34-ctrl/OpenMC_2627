"""Fast regression checks. These use saved data and never launch neutron transport."""

from dataclasses import replace
import json
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from experiment import (ARCHIVE, BED, FIT, MASSES, ORIGINALS, RINGS, Experiment, Geometry,
                        Settings, helium_rows, validate)
import views


class GeometryTests(unittest.TestCase):
    def test_reproduce_all_archived_sections(self):
        archive = pd.read_csv(ARCHIVE / "sections.csv")
        count = 0
        for mass in MASSES:
            for g in ORIGINALS:
                parts, zones = g.load(Settings(mass_mg=mass)).sections()
                prior = archive[(archive.oxide_mg == mass) & (archive.geometry == g.name)]
                self.assertEqual([s[0] for s in parts + zones], prior.region.tolist())
                dims = np.array([s[1:] for s in parts + zones]) * 10
                columns = ["inner_mm", "outer_mm", "bottom_mm", "top_mm"]
                np.testing.assert_allclose(dims, prior[columns].to_numpy(), atol=1e-12)
                count += len(dims)
        self.assertEqual(count, 196)

    def test_custom_mass_and_discretization(self):
        for layers in (1, 3, 5):
            for radial in (1, 2, 4):
                g = Geometry("trial", layers, inner_mm=1.0, gap_mm=1.5, offset_mm=0.1)
                settings = Settings(mass_mg=72.5, radial=radial, density=1.9)
                _, zones = g.load(settings).sections()
                self.assertEqual(len(zones), (4 if layers == 1 else layers) * radial)
                masses = [1000*settings.density*np.pi*(b*b-a*a)*(hi-lo)
                          for _, a, b, lo, hi in zones]
                np.testing.assert_allclose(masses, settings.mass_mg/len(zones), rtol=1e-10)

    def test_reject_invalid_cases(self):
        for bad in (dict(layers=0), dict(inner_mm=2.5), dict(outer_mm=3.1),
                    dict(gap_mm=-0.1), dict(support_mm=-1), dict(offset_mm=np.nan),
                    dict(outer_mm=3, spacers=True)):
            with self.assertRaises(ValueError):
                Geometry("bad", **bad)
        for designs in ([BED, BED], [replace(RINGS, layers=3)], [Geometry("helium")],
                        [Geometry("huge", layers=5, gap_mm=6)]):
            with self.assertRaises(ValueError):
                validate(Settings(), designs)
        with self.assertRaises(ValueError):
            Geometry("../bed")
        for bad in (dict(seed=-1), dict(radial=0), dict(mass_mg=0), dict(assay="typo")):
            with self.assertRaises(ValueError):
                Settings(**bad)

    def test_saved_cases_and_gains(self):
        count = 0
        for mass in MASSES:
            for assay in ["reference", "reduced"] + (["enrichment97"] if mass == 100 else []):
                settings = Settings(mass_mg=mass, assay=assay)
                metrics, steps = views.results(settings, ORIGINALS)
                self.assertEqual(len(steps), 48*len(metrics))
                self.assertAlmostEqual(metrics.loc["bed", "coupled_24h_pct"], 0)
                self.assertAlmostEqual(metrics.loc["bed", "after24_tb_per_million"],
                                       1e6*metrics.loc["bed", "after24_tb_per_initial_gd160"])
                count += len(metrics)
        self.assertEqual(count, 36)
        for change in (dict(mass_mg=75), dict(assay="enrichment97", mass_mg=50),
                       dict(density=1.5), dict(seed=300001)):
            with self.assertRaises(ValueError):
                views.archive_selection(Settings(**change))
        with self.assertRaises(ValueError):
            views.results(Settings(), [BED, Geometry("custom")])

    def test_check_and_run_order(self):
        cfg = Settings()
        rows = helium_rows(cfg)
        self.assertTrue(all(r["passed"] for r in rows))
        self.assertEqual([r["target"] for r in rows], [7.03e13, 3.83e13, 3.02e13, 1.44e13])
        self.assertEqual(cfg.histories, 755000)
        self.assertEqual(cfg.first_seed, 242001)
        self.assertEqual(cfg.helium_seed, FIT["validation_seed"])
        with TemporaryDirectory() as root:
            run = Experiment(cfg, root)
            self.assertEqual(Experiment.open(run.path).settings, cfg)
            with self.assertRaisesRegex(RuntimeError, "helium"):
                run.simulate(BED)
            flux = np.array([r["target"] for r in rows])
            flux[-1] *= 1.03
            failed = helium_rows(cfg, flux, np.ones(4))
            self.assertFalse(failed[-1]["passed"])
            folder = run.path / "helium"
            folder.mkdir()
            (folder / "check.json").write_text(json.dumps(dict(rows=failed)))
            with self.assertRaisesRegex(RuntimeError, "helium"):
                run.simulate(BED)
            (folder / "check.json").write_text(json.dumps(dict(rows=rows)))
            with self.assertRaisesRegex(RuntimeError, "packed bed"):
                run.simulate(RINGS)


if __name__ == "__main__":
    unittest.main()
