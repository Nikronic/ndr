"""Verify the refactored training entry point without executing the trainer."""

import os
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ndr.training import ENDRConfig, train
from ndr.solver import configure_threads
from training import train_xdg


ROOT = Path(__file__).resolve().parents[2]


class TrainingEntrypoint(unittest.TestCase):
    def test_import_needs_neither_torch_nor_fem(self):
        subprocess.run(
            [sys.executable, "-S", "-c",
             "import sys; import ndr; from training import train_xdg; "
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

    def test_cpu_selection_does_not_change_cuda_availability(self):
        def available():
            return True

        torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=available),
            autograd=SimpleNamespace(set_detect_anomaly=lambda enabled: nullcontext()),
            device=str,
        )
        config = ENDRConfig(Path("problem.json"), sigma=2)
        with patch.dict(sys.modules, {"torch": torch}), patch(
            "ndr.training.configure_threads"
        ), patch("ndr.training._train") as trainer:
            train(config, "output")
        trainer.assert_called_once_with(config, "output", "cpu")
        self.assertIs(torch.cuda.is_available, available)

    def test_thread_setup_uses_the_meshfem_export(self):
        threads = []
        parallelism = SimpleNamespace(
            set_max_num_tbb_threads=lambda count: threads.append(("tbb", count)),
            set_gradient_assembly_num_threads=lambda count: threads.append(("gradient", count)),
        )
        modules = {
            "MeshFEM": SimpleNamespace(parallelism=parallelism),
            "parallelism": None,
            "psutil": SimpleNamespace(cpu_count=lambda logical: 4),
        }
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {"MESHFEM_NUM_THREADS": "12"}):
            with patch("ndr.solver.prepare_bindings"):
                configure_threads()
        self.assertEqual(threads, [("tbb", 12), ("gradient", 8)])
