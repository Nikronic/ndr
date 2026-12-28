"""Paper compliance acceptance and saved run provenance without FEM."""

import csv
import math
from pathlib import Path
import unittest

from reproduction.paper_checks import accepted, read_run_logs
from reproduction.verify_figure2 import PAPER_COMPLIANCE
from reproduction.verify_figure4 import ARCHIVED_WIDTH, PAPER_PANELS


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


class Figure4Acceptance(unittest.TestCase):
    def test_archived_grid_matches_paper_and_completed_logs(self):
        width = ARCHIVED_WIDTH
        grid = f"{width}x{width // 3}"
        stem = f"figure4-{grid}-logged"
        output = REPRO / "results" / f"{stem}-paper-grid.csv"
        reference = REPRO / "reference" / f"{stem}-metrics.csv"
        self.assertEqual(output.read_bytes(), reference.read_bytes())
        with reference.open() as stream:
            rows = {int(row["sigma"]): row for row in csv.DictReader(stream)}
        cases = {sigma: j for panel in PAPER_PANELS for x, sigma, j in panel if x == width}
        self.assertEqual(set(rows), set(cases))
        expected_runs = {
            (width, sigma): f"mbb-{grid}-s{sigma}" for sigma in cases
        }
        logged = read_run_logs(expected_runs)
        self.assertTrue((REPRO / "reference" / f"{stem}-fields.npz").is_file())
        for sigma, published in cases.items():
            run = expected_runs[width, sigma]
            with self.subTest(sigma=sigma):
                row = rows[sigma]
                j, volume = logged[run]
                change = (j - published) / published
                self.assertEqual(row["grid"], grid)
                self.assertEqual(row["run"], run)
                self.assertEqual(float(row["published_J"]), published)
                self.assertEqual(float(row["logged_J"]), j)
                self.assertEqual(float(row["volume"]), volume)
                self.assertAlmostEqual(float(row["relative_change"]), change)
                self.assertTrue(accepted(change, volume))
                self.assertEqual(row["within_tolerance"], "True")
                self.assertTrue((REPRO / "reference/checkpoints" / f"{run}.pt").is_file())
