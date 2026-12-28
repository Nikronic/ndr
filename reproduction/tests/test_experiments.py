"""Verify the Python experiment workflow using a stubbed trainer."""

import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ndr import mbb_quick, sweep
from ndr.problems import load_problem


class ExperimentTests(unittest.TestCase):
    def test_quick_preset_overrides_the_archived_grid(self):
        config = mbb_quick()
        problem = load_problem(config)
        self.assertEqual(problem["gridDimensions"], [90, 30])
        self.assertEqual(problem["seed"], 88)
        self.assertEqual(config.iterations, 10)

    def test_sweep_covers_every_integer_at_the_requested_scales(self):
        def fake_train(config, output_dir):
            return SimpleNamespace(
                grid=config.grid, steps=config.iterations, compliance=300., volume=.3,
                manifest=output_dir / "result.json",
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            with patch("ndr.optimization.experiments.train", side_effect=fake_train) as train:
                results = sweep(mbb_quick(), range(2, 14), root)
            self.assertEqual(len(results), 12)
            self.assertEqual([call[0][0].sigma for call in train.call_args_list], list(range(2, 14)))
            with (root / "summary.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[-1]["manifest"], "sigma-13/result.json")

    def test_interruption_preserves_completed_rows_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            completed = SimpleNamespace(
                grid=(90, 30), steps=10, compliance=300., volume=.3,
                manifest=root / "sigma-2" / "result.json",
            )
            with patch("ndr.optimization.experiments.train", side_effect=[completed, RuntimeError("failed")]):
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    sweep(mbb_quick(), (2, 3), root)
            with (root / "summary.csv").open() as stream:
                self.assertEqual([row["sigma"] for row in csv.DictReader(stream)], ["2"])
            with self.assertRaises(FileExistsError):
                sweep(mbb_quick(), (2,), root)
