"""Verify reusable Python components and assets from outside the checkout."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import json

import torch

from ndr.filters import GaussianSmoothingFilter, ProjectionFilter, SmoothingFilter, functional
from ndr.problems import resolve_problem
from ndr.problems._assets import voxelfem_root


ROOT = Path(__file__).resolve().parents[2]


class PackageLayout(unittest.TestCase):
    def test_custom_problem_resolves_a_sidecar_from_any_working_directory(self):
        with tempfile.TemporaryDirectory() as output:
            copied = Path(output) / "platform"
            shutil.copytree(ROOT / "examples/off_center_platform", copied)
            config = SimpleNamespace(problem=copied / "problem.json", grid=None, volume=None)
            previous = Path.cwd()
            os.chdir(output)
            try:
                problem = resolve_problem(config)
            finally:
                os.chdir(previous)
            self.assertEqual(Path(problem["BC_PATH"]), copied / "supports_and_load.bc")
            self.assertEqual(problem["gridDimensions"], [300, 150])

            material = copied / "platform.material"
            material.write_text("material")
            definition = json.loads((copied / "problem.json").read_text())
            definition["MATERIAL_PATH"] = material.name
            (copied / "problem.json").write_text(json.dumps(definition))
            problem = resolve_problem(config)
            self.assertEqual(Path(problem["MATERIAL_PATH"]), material)

            (copied / "supports_and_load.bc").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "BC_PATH"):
                resolve_problem(config)

    def test_voxel_cli_accepts_a_custom_problem_and_overrides_mesh_settings(self):
        from ndr.cli import main

        with tempfile.TemporaryDirectory() as output:
            copied = Path(output) / "platform"
            shutil.copytree(ROOT / "examples/off_center_platform", copied)
            with patch("ndr.cli.voxel.run_voxel") as run_voxel:
                main([
                    "voxel", "--prob", str(copied / "problem.json"),
                    "--grid", "[320,160]", "--v0", ".35", "--iter", "7",
                ])
            config, destination = run_voxel.call_args[0]
            self.assertEqual(config.problem, copied / "problem.json")
            self.assertEqual(config.grid, (320, 160))
            self.assertEqual(config.volume, .35)
            self.assertEqual(config.iterations, 7)
            self.assertEqual(destination, "logs")

    def test_bundled_problem_and_cli_from_another_working_directory(self):
        source = """
import sys
from ndr import VoxelConfig
from ndr.problems import problem_path, resolve_asset, resolve_problem

short = problem_path("2d/bridge.json")
assert short.is_file()
assert short == problem_path("problems/2d/bridge.json")
config = VoxelConfig(short, grid=(24, 12), volume=.4)
problem = resolve_problem(config)
assert problem["gridDimensions"] == [24, 12]
assert problem["maxVolume"] == [.4]
assert resolve_asset(problem["BC_PATH"]).is_file()
assert "torch" not in sys.modules and "pyVoxelFEM" not in sys.modules
"""
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        with tempfile.TemporaryDirectory() as output:
            subprocess.run([sys.executable, "-S", "-c", source], cwd=output, env=env, check=True)
            help_text = subprocess.check_output(
                [sys.executable, "-S", "-m", "ndr", "voxel", "--help"],
                cwd=output, env=env, universal_newlines=True,
            )
        self.assertIn("--target-compliance", help_text)
        self.assertIn("--output", help_text)

    def test_native_location_can_be_configured_and_diagnoses_a_bad_path(self):
        with tempfile.TemporaryDirectory() as output:
            native = Path(output)
            with patch.dict(os.environ, {"NDR_VOXELFEM_ROOT": output}):
                with self.assertRaisesRegex(ImportError, "NDR_VOXELFEM_ROOT"):
                    voxelfem_root()
                (native / "python/helpers").mkdir(parents=True)
                self.assertEqual(voxelfem_root(), native)

    def test_filter_modules_match_their_tensor_operations(self):
        density = torch.arange(64, dtype=torch.float32).reshape(8, 8) / 64
        torch.testing.assert_allclose(
            ProjectionFilter(beta=2, device="cpu")(density),
            functional.projection_filter(density, 2),
        )
        torch.testing.assert_allclose(SmoothingFilter(1)(density), functional.smoothing_filter(density, 1))
        torch.testing.assert_allclose(
            GaussianSmoothingFilter(1)(density), functional.gaussian_filter(density, 1),
        )
