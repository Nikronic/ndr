"""Verify that run metadata can be used without the scientific environment."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ndr import load_result, mbb_quick
from ndr.problems import load_problem
from ndr.io.results import TrainingResult, checkpoint_volume_settings, write_result


ROOT = Path(__file__).resolve().parents[2]


class SavedManifests(unittest.TestCase):
    def test_metadata_survives_moving_the_run_and_loads_with_only_stdlib(self):
        config = mbb_quick()
        with tempfile.TemporaryDirectory() as output:
            original = Path(output) / "original"
            weights = original / "weights"
            weights.mkdir(parents=True)
            manifest = weights / "result.json"
            result = TrainingResult(
                compliance=300., binary_compliance=302., volume=.3, steps=10, seed=88,
                grid=(90, 30), checkpoint=weights / "model.pt", density=original / "density.npy",
                manifest=manifest, preview=original / "preview.png",
            )
            write_result(result, config, load_problem(config))
            moved = Path(output) / "moved"
            original.rename(moved)
            path = moved / "weights" / "result.json"
            saved = load_result(path)
            self.assertEqual(saved.result.density, moved / "density.npy")
            self.assertEqual(saved.result.preview, moved / "preview.png")
            subprocess.run(
                [
                    sys.executable, "-S", "-c",
                    "import sys; from ndr import load_result; "
                    "assert load_result(sys.argv[1]).result.grid == (90, 30); "
                    "assert 'torch' not in sys.modules and 'pyVoxelFEM' not in sys.modules",
                    str(path),
                ],
                cwd=output, check=True, env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
            )

    def test_sampler_metadata_only_applies_to_the_named_checkpoint(self):
        with tempfile.TemporaryDirectory() as output:
            folder = Path(output)
            (folder / "result.json").write_text(json.dumps({
                "checkpoint": "final.pt",
                "settings": {"volume_method": "constrained_sigmoid"},
                "problem": {"maxVolume": [.3]},
            }))
            self.assertEqual(checkpoint_volume_settings(folder / "final.pt"),
                             ("constrained_sigmoid", .3))
            self.assertEqual(checkpoint_volume_settings(folder / "intermediate.pt"), (None, None))
            self.assertEqual(checkpoint_volume_settings(folder / "archived" / "old.pt"), (None, None))
