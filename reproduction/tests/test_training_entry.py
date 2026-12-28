"""Verify the refactored training entry point without executing the trainer."""

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from ndr.optimization.endr import ENDRConfig, train
from ndr.fem.solver import configure_threads
from ndr.cli import train as train_command


ROOT = Path(__file__).resolve().parents[2]


class TrainingEntrypoint(unittest.TestCase):
    def test_import_needs_neither_torch_nor_fem(self):
        subprocess.run(
            [sys.executable, "-S", "-c",
             "import sys; import ndr; from ndr.cli import main; "
             "assert 'torch' not in sys.modules and 'pyVoxelFEM' not in sys.modules"],
            cwd=ROOT, check=True, env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
        )

    def test_legacy_flags_become_an_explicit_config(self):
        with patch.object(train_command, "train") as train, patch.dict(os.environ, {"NDR_LOG_DIR": "saved"}):
            from ndr.cli import main

            main(["train",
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

    def test_train_loads_the_internal_runner_on_demand(self):
        run_training = Mock()
        config = ENDRConfig(Path("problem.json"), sigma=2)
        with patch.dict(sys.modules, {"ndr.optimization._trainer": SimpleNamespace(run_training=run_training)}):
            self.assertIs(train(config, "output"), run_training.return_value)
        run_training.assert_called_once_with(config, "output")

    def test_opt_in_previews_follow_checkpoint_steps(self):
        from ndr.optimization import _trainer

        config = ENDRConfig(
            Path("problem.json"), sigma=6, iterations=10, checkpoint_count=5,
            checkpoint_previews=True,
        )
        density = object()
        run = SimpleNamespace(
            config=config, grid=(3, 2), history=[], started=0, log=Mock(),
            problem={"problem_name": "test"}, model=Mock(),
            artifacts=Mock(run_id="test"), policy=Mock(),
            _model_input=Mock(), _new_compliance_problem=Mock(return_value=(None, None)),
            _evaluate=Mock(),
        )
        run.policy.physical_density.return_value = density
        with patch.object(_trainer.torch.optim, "Adam"), patch.object(
            _trainer, "tqdm", side_effect=lambda steps, **kwargs: steps,
        ):
            _trainer._TrainingRun.run(run)

        self.assertEqual(
            run.artifacts.save_checkpoint_preview.call_args_list,
            [call(density, step) for step in (2, 4, 6, 8, 10)],
        )

    def test_cpu_selection_leaves_cuda_probe_in_place(self):
        import torch

        from ndr.optimization import _trainer

        config = ENDRConfig(Path("problem.json"), sigma=2)
        with patch.object(torch.cuda, "is_available", return_value=True) as cuda_probe, patch.object(
            _trainer, "configure_threads"
        ), patch.object(_trainer, "_TrainingRun") as run:
            self.assertIs(train(config, "output"), run.return_value.run.return_value)
            self.assertIs(torch.cuda.is_available, cuda_probe)
        run.assert_called_once_with(config, "output", torch.device("cpu"))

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
            with patch("ndr.fem.solver.prepare_bindings"):
                configure_threads()
        self.assertEqual(threads, [("tbb", 12), ("gradient", 8)])
