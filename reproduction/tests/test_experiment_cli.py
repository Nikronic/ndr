"""Verify CLI dispatch without training or importing the native solver."""

from pathlib import Path
import unittest
from unittest.mock import patch

from ndr import mbb_paper, mbb_quick
from ndr.cli._main import main


class ExperimentCLI(unittest.TestCase):
    def test_default_sweep_is_a_single_short_smoke_run(self):
        with patch("ndr.cli._main.sweep", return_value=[]) as sweep, patch("builtins.print"):
            main(["sweep", "runs/quick"])
        sweep.assert_called_once_with(mbb_quick(), (2,), Path("runs/quick"))

    def test_paper_sweep_uses_all_twelve_scales(self):
        with patch("ndr.cli._main.sweep", return_value=[]) as sweep, patch("builtins.print"):
            main(["sweep", "runs/paper", "--preset", "paper"])
        sweep.assert_called_once_with(mbb_paper(), tuple(range(2, 14)), Path("runs/paper"))

    def test_sweep_flags_override_the_python_preset(self):
        with patch("ndr.cli._main.sweep", return_value=[]) as sweep, patch("builtins.print"):
            main(["sweep", "runs/short", "--sigma", "2", "6.5", "--grid", "24", "8",
                  "--steps", "12", "--device", "cuda"])
        config, sigmas, output = sweep.call_args[0]
        self.assertEqual((config.grid, config.iterations, config.device), ((24, 8), 12, "cuda"))
        self.assertEqual(sigmas, [2., 6.5])
        self.assertEqual(output, Path("runs/short"))

    def test_check_only_validates_the_selected_environment(self):
        with patch("ndr.cli._main.check_runtime", return_value=("1.7.0", "native.so")) as check:
            with patch("builtins.print") as print_result:
                main(["check", "--device", "cuda"])
        check.assert_called_once_with("cuda")
        self.assertIn("native.so", print_result.call_args[0][0])
