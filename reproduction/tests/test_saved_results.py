"""Checks on saved reproduction results. No training or FEM runs."""

import csv
import math
from pathlib import Path
import unittest

from reproduction.verify_figure2 import PAPER_COMPLIANCE, accepted


REPRO = Path(__file__).resolve().parents[1]


class Figure2Acceptance(unittest.TestCase):
    def test_compliance_and_volume_limits(self):
        self.assertTrue(accepted(-0.02, 0.3))
        self.assertTrue(accepted(0.01, 0.3))
        self.assertFalse(accepted(-0.0201, 0.3))
        self.assertFalse(accepted(0.0101, 0.3))
        self.assertFalse(accepted(-0.01, 0.2994))
        self.assertFalse(accepted(math.nan, 0.3))

    def test_reference_records_all_accepted_results(self):
        with (REPRO / "reference/figure2-metrics.csv").open() as stream:
            rows = {int(row["sigma"]): row for row in csv.DictReader(stream)}
        self.assertEqual(set(rows), set(PAPER_COMPLIANCE))
        for sigma, published in PAPER_COMPLIANCE.items():
            with self.subTest(sigma=sigma):
                row = rows[sigma]
                change = (float(row["verified_J"]) - published) / published
                self.assertEqual(float(row["published_J"]), published)
                self.assertAlmostEqual(float(row["relative_change"]), change)
                self.assertTrue(accepted(change, float(row["volume"])))
                self.assertEqual(row["within_tolerance"], "True")


class NeuralUpsamplingResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (REPRO / "results/figure5-neural-paper-grids.csv").open() as stream:
            cls.rows = list(csv.DictReader(stream))

    def test_complete_paper_grid_sweep(self):
        expected = {(s, x, x // 3) for s in (2, 4, 6, 7, 9, 13) for x in range(300, 901, 75)}
        coordinates = [(int(r["sigma"]), int(r["nx"]), int(r["ny"])) for r in self.rows]
        self.assertEqual(len(coordinates), len(expected))
        self.assertEqual(set(coordinates), expected)

    def test_source_grid_and_method(self):
        for row in self.rows:
            with self.subTest(sigma=row["sigma"], width=row["nx"]):
                self.assertEqual((row["method"], row["source_nx"], row["source_ny"]), ("neural", "300", "100"))

    def test_compliance_measurements(self):
        for row in self.rows:
            with self.subTest(sigma=row["sigma"], width=row["nx"]):
                start, end, raw = (float(row[k]) for k in (
                    "oc_start_compliance", "oc_final_compliance", "raw_upsampled_compliance"))
                self.assertTrue(all(math.isfinite(x) and x > 0 for x in (start, end, raw)))
                self.assertAlmostEqual(start - end, float(row["oc_compliance_reduction"]), places=9)
                self.assertAlmostEqual(raw - end, float(row["raw_to_final_compliance_reduction"]), places=9)
                self.assertAlmostEqual(start - raw, float(row["filter_compliance_change"]), places=9)

    def test_final_volume_and_stopping_criterion(self):
        for row in self.rows:
            with self.subTest(sigma=row["sigma"], width=row["nx"]):
                self.assertAlmostEqual(float(row["oc_final_volume"]), .3, places=6)
                self.assertEqual(row["converged"], "True")
                self.assertLessEqual(float(row["mean_squared_change"]), 1e-7)

    def test_reference_transfer_at_sigma_13(self):
        row, = [r for r in self.rows if r["sigma"] == "13" and r["nx"] == "900"]
        self.assertAlmostEqual(float(row["raw_upsampled_compliance"]), 290.8835251, places=5)
        self.assertAlmostEqual(float(row["oc_final_compliance"]), 290.0209412, places=5)
        self.assertLess(abs(float(row["raw_to_final_compliance_reduction"])), 1.0)
