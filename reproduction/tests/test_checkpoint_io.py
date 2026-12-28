"""Verify checkpoint compatibility and artifact paths without a solver."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from ndr import load_result, mbb_quick
from ndr.io._artifacts import TrainingArtifacts
from ndr.io.checkpoints import read_checkpoint, restore_checkpoint, write_checkpoint
from ndr.problems import load_problem
from ndr.models import MLP


def small_model(sigma=2):
    return MLP(n_neurons=6, embedding_size=4, scale=sigma, device="cpu")


class CheckpointIO(unittest.TestCase):
    def test_checkpoint_preview_writes_image_order_with_a_fixed_density_scale(self):
        config = replace(mbb_quick(), grid=(3, 2))
        density = torch.tensor([0., .25, .5, .75, .85, 1.]).reshape(1, 3, 2, 1)
        with tempfile.TemporaryDirectory() as directory:
            output = TrainingArtifacts(directory, config, load_problem(config))
            output.save_checkpoint_preview(density, 1000)
            path = output.images / "progress-step-001000.png"
            with Image.open(path) as image:
                self.assertEqual(image.size, (3, 2))
                expected = 255 * (1 - density.reshape(3, 2).numpy().T)
                np.testing.assert_allclose(np.asarray(image)[:, :, 0], expected, atol=1)

    def test_round_trip_keeps_legacy_optimizer_and_step_payload(self):
        source = small_model()
        optimizer = torch.optim.Adam(source.parameters(), lr=1e-5)
        parameter = next(source.parameters())
        optimizer.state[parameter] = {
            "step": 3,
            "exp_avg": torch.ones_like(parameter),
            "exp_avg_sq": torch.full_like(parameter, 2),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pt"
            write_checkpoint(path, source, optimizer=optimizer, step=0)
            self.assertEqual(
                set(read_checkpoint(path)),
                {"scale", "B", "model_state_dict", "step", "optim_state_dict"},
            )
            target = small_model(sigma=4)
            restored_optimizer = torch.optim.Adam(target.parameters())
            self.assertEqual(restore_checkpoint(path, target, optimizer=restored_optimizer), 0)
            self.assertTrue(torch.equal(source.B, target.B))
            self.assertEqual(target.scale, source.scale)
            for name, value in source.state_dict().items():
                self.assertTrue(torch.equal(value, target.state_dict()[name]))
            state = restored_optimizer.state[next(target.parameters())]
            self.assertEqual(state["step"], 3)
            self.assertTrue(torch.equal(state["exp_avg_sq"], optimizer.state[parameter]["exp_avg_sq"]))
            self.assertEqual(restored_optimizer.param_groups[0]["lr"], 1e-5)

    def test_failed_write_preserves_the_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing.pt"
            model = small_model()
            write_checkpoint(path, model)
            original = path.read_bytes()

            def partial_save(payload, destination):
                Path(destination).write_bytes(b"partial write")
                raise OSError("disk full")

            with patch("ndr.io.checkpoints.torch.save", side_effect=partial_save):
                with self.assertRaisesRegex(OSError, "disk full"):
                    write_checkpoint(path, model)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_manifest_paths_resolve_to_the_exported_files(self):
        config = replace(mbb_quick(), grid=(3, 2), run_id="result")
        problem = load_problem(config)
        density = torch.linspace(.1, .6, 6).reshape(1, 3, 2, 1)
        with tempfile.TemporaryDirectory() as directory:
            output = TrainingArtifacts(directory, config, problem)
            result = output.finish(
                small_model(), density, None, "final_test", [310., 305.],
                compliance=300., binary_compliance=302.,
            )
            metadata = json.loads(result.manifest.read_text())
            self.assertEqual(metadata["steps"], 2)
            self.assertEqual(metadata["settings"]["run_id"], "result")
            for name in ("checkpoint", "density", "preview"):
                artifact = (result.manifest.parent / metadata[name]).resolve()
                self.assertEqual(artifact, getattr(result, name))
                self.assertTrue(artifact.is_file())
            saved = load_result(result.manifest)
            self.assertEqual(saved.result, result)
            self.assertEqual(saved.settings["run_id"], "result")
            np.testing.assert_array_equal(saved.read_density(), density.reshape(3, 2).numpy().T)
