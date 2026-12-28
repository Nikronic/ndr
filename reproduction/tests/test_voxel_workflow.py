"""Verify voxel orchestration with stubbed solvers and saved arrays."""

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ndr import VoxelConfig, load_result, mbb_voxel_smoke
from ndr.optimization.voxel_solver import VoxelSolution, _run_oc
from ndr.io._artifacts import VoxelArtifacts
from ndr.problems import resolve_problem
from ndr.io.density import read_legacy_density
from ndr.fem.solver import compliance_problem
from ndr.cli import main, voxel as voxel_command


class VoxelWorkflow(unittest.TestCase):
    def test_legacy_cli_keeps_radius_and_compliance_target(self):
        with patch.object(voxel_command, "run_voxel") as run, patch.dict(
            os.environ, {"NDR_LOG_DIR": "saved"}
        ):
            main(["voxel",
                "--jid", "cold-oc", "--prob", "problems/2d/mbb_beam.json", "--grid", "[900,300]",
                "--v0", ".3", "--mgl", "0", "--iter", "3000", "--optim", "OC",
                "--radius", "1", "--target-compliance", "290.884",
            ])
        run.assert_called_once_with(VoxelConfig(
            Path("problems/2d/mbb_beam.json"), grid=(900, 300), volume=.3, multigrid_levels=0,
            iterations=3000, radius=1, target_compliance=290.884, run_id="cold-oc",
        ), "saved")

    def test_oc_logs_pre_update_compliance_and_stops_before_an_extra_update(self):
        config = VoxelConfig(Path("mbb.json"), iterations=10, target_compliance=300.)
        simulator = object()
        top = Mock()
        top.evaluateObjective.side_effect = [200., 155., 150., 150.]
        optimizer, save_step = Mock(), Mock()
        events = []
        optimizer.step.side_effect = lambda: events.append("step")
        save_step.side_effect = lambda source, step: events.append((source, step))
        history = []
        with patch("sys.stderr"):
            steps = _run_oc(config, simulator, top, optimizer, history, save_step, 0)
        self.assertEqual(history, [400., 310., 300.])
        self.assertEqual(steps, 2)
        self.assertEqual(events, [(simulator, 0), "step", (simulator, 1), "step"])

    def test_endr_tunes_multigrid_before_constructing_its_native_problem(self):
        simulator = Mock()
        objective = SimpleNamespace()
        top = Mock()

        def construct(sim, obj, constraints, filters):
            self.assertEqual(obj.tol, 1e-4)
            self.assertTrue(obj.fullMultigrid)
            self.assertEqual(obj.mgSmoothingIterations, 2)
            self.assertEqual(filters, [])
            return top

        modules = {
            "pyVoxelFEM": SimpleNamespace(
                TotalVolumeConstraint=Mock(),
                MultigridComplianceObjective=Mock(return_value=objective),
                TopologyOptimizationProblem=construct,
            ),
            "ipopt_helpers": SimpleNamespace(
                initializeTensorProductSimulator=Mock(return_value=simulator)
            ),
        }
        config = mbb_voxel_smoke()
        with patch.dict(sys.modules, modules), patch("ndr.fem.solver.prepare_bindings"):
            self.assertEqual(
                compliance_problem(resolve_problem(config), config.grid, config.volume, 2),
                (simulator, top),
            )
        simulator.multigridSolver.assert_called_once_with(2)

    def test_voxel_manifest_points_to_the_legacy_field_and_preview(self):
        config = VoxelConfig(Path("problems/2d/mbb_beam.json"), grid=(3, 2), run_id="oc")
        density = np.array([.1, .2, .3, .4, .5, .6])
        solution = VoxelSolution(
            SimpleNamespace(getDensities=lambda: density), 300., 310., [325., 305.], 2,
        )
        with tempfile.TemporaryDirectory() as output:
            result = VoxelArtifacts(output, config, resolve_problem(config)).finish(
                solution, density, "voxel"
            )
            manifest = json.loads(result.manifest.read_text())
            self.assertEqual(manifest["grid"], [3, 2])
            self.assertEqual(manifest["steps"], 2)
            self.assertEqual(result.density.name, "voxel_gt.npy")
            self.assertTrue(result.preview.is_file())
            self.assertEqual(result.manifest.parent / manifest["density"], result.density)
            self.assertEqual(load_result(result.manifest).result, result)
            np.testing.assert_array_equal(read_legacy_density(result.density), density.reshape(3, 2).T)
