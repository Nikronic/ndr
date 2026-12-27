"""Verify the refactored training entry point without executing the trainer."""

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ndr.training import ENDRConfig, _legacy_device
from training import train_xdg


ROOT = Path(__file__).resolve().parents[2]


class TrainingEntrypoint(unittest.TestCase):
    def test_import_needs_neither_torch_nor_fem(self):
        subprocess.run(
            [sys.executable, "-S", "-c",
             "import sys; from training import train_xdg; "
             "assert 'torch' not in sys.modules and 'pyVoxelFEM' not in sys.modules"],
            cwd=ROOT, check=True,
        )

    def test_legacy_flags_become_an_explicit_config(self):
        with patch.object(train_xdg, "train") as train, patch.dict(os.environ, {"NDR_LOG_DIR": "saved"}):
            train_xdg.main([
                "--jid", "regression", "--prob", "problems/2d/mbb_beam.json", "--grid", "[300,100]",
                "--sigma", "2", "--v0", ".3", "--device", "cuda", "--mgl", "0", "--iter", "5000",
                "--nn", "256", "--es", "1024", "--nl", "4", "--lr", "1e-5", "--cs", "1",
                "--volume-cap", "1500",
            ])
        train.assert_called_once_with(ENDRConfig(
            problem=Path("problems/2d/mbb_beam.json"), sigma=2, grid=(300, 100), volume=.3,
            multigrid_levels=0, device="cuda", width=256, learning_rate=1e-5,
            checkpoint_count=1, run_id="regression",
        ), "saved")

    def test_cpu_compatibility_flag_is_restored_on_failure(self):
        def available():
            return True

        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=available))
        with self.assertRaisesRegex(RuntimeError, "training failed"):
            with _legacy_device(torch, "cpu"):
                self.assertFalse(torch.cuda.is_available())
                raise RuntimeError("training failed")
        self.assertIs(torch.cuda.is_available, available)
