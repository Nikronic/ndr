"""Manually run these checks with the historical Python and VoxelFEM environment."""

import csv
import json
from pathlib import Path
import unittest

import numpy as np

from reproduction import check_gradient, report, upsample
from reproduction.verify_figure2 import PAPER_COMPLIANCE
from reproduction.verify_figure4 import ARCHIVED_WIDTH, PAPER_PANELS
import pyVoxelFEM
import utils


REPRO = Path(__file__).resolve().parents[1]
REFERENCE = REPRO / "reference"
ROOT = REPRO.parent


class NumericalReference(unittest.TestCase):
    def config(self, grid):
        config = json.loads((ROOT / "problems/2d/mbb_beam.json").read_text())
        config["gridDimensions"] = list(grid)
        return config

    def test_rectangular_cell_center_coordinates(self):
        grid = (3, 2)
        xy = utils.get_mgrid(grid, utils.cell_center_domain(grid), flatten=False).numpy()
        np.testing.assert_allclose(xy[:, 0, 0], [1 / 6, .5, 5 / 6], atol=1e-7)
        np.testing.assert_allclose(xy[0, :, 1], [.25, .75], atol=1e-7)

    def test_historical_gradients(self):
        check_gradient.main()

    def test_uniform_start_oc_reduces_compliance_at_target_volume(self):
        config = self.config((24, 8))
        volume = config["maxVolume"][0]
        simulator = report.initializeTensorProductSimulator(
            config["orderFEM"], config["domainCorners"], config["gridDimensions"],
            volume, config["E0"], config["Emin"], config["SIMPExponent"],
            str(ROOT / config["MATERIAL_PATH"]), str(ROOT / config["BC_PATH"]),
        )
        objective = pyVoxelFEM.ComplianceObjective(simulator)
        filters = [pyVoxelFEM.SmoothingFilter(), pyVoxelFEM.ProjectionFilter()]
        problem = pyVoxelFEM.TopologyOptimizationProblem(
            simulator, objective, [pyVoxelFEM.TotalVolumeConstraint(volume)], filters)
        problem.setVars(np.full(24 * 8, volume))
        initial = problem.evaluateObjective()
        pyVoxelFEM.OCOptimizer(problem).step()
        self.assertLess(problem.evaluateObjective(), initial)
        np.testing.assert_allclose(simulator.getDensities().mean(), volume, atol=1e-6, rtol=0)

    def test_figure2_fields_and_frozen_models(self):
        self.check_fields_and_models("figure2", {(300, sigma) for sigma in PAPER_COMPLIANCE})

    def test_figure4_fields_and_frozen_models(self):
        cases = {(width, sigma) for row in PAPER_PANELS for width, sigma, _ in row
                 if width == ARCHIVED_WIDTH}
        self.check_fields_and_models(
            f"figure4-{ARCHIVED_WIDTH}x{ARCHIVED_WIDTH // 3}-logged", cases, "logged_J"
        )

    def check_fields_and_models(self, figure, cases, compliance_key="verified_J"):
        with (REFERENCE / f"{figure}-metrics.csv").open() as stream:
            metrics = {row["run"]: row for row in csv.DictReader(stream)}
        runs = {(width, sigma): f"mbb-{width}x{width // 3}-s{sigma}" for width, sigma in cases}
        self.assertEqual(set(metrics), set(runs.values()))
        with np.load(REFERENCE / f"{figure}-fields.npz") as reference:
            self.assertEqual(set(reference.files), set(metrics))
            for (width, _), run in sorted(runs.items()):
                with self.subTest(run=run):
                    grid = (width, width // 3)
                    row = metrics[run]
                    field = reference[run]
                    self.assertEqual(field.shape, grid[::-1])
                    j, _ = report.independent_compliances(field, self.config(grid))
                    np.testing.assert_allclose(j, float(row[compliance_key]), rtol=2e-6)
                    generated = upsample.sample_neural_field(
                        run, grid, checkpoint=REFERENCE / "checkpoints" / f"{run}.pt")
                    self.assertLess(float(np.mean(np.abs(generated - field))), 2e-5)
                    np.testing.assert_allclose(generated.mean(), field.mean(), atol=2e-6)

    def test_large_grid_upsampled_field(self):
        run = "mbb-300x100-s13"
        field = upsample.sample_neural_field(
            run, (900, 300), checkpoint=REFERENCE / "checkpoints" / f"{run}.pt")
        with np.load(REFERENCE / f"{run}-to-900x300.npz") as saved:
            np.testing.assert_allclose(field, saved["initial"], atol=5e-5, rtol=0)
        j, _ = report.independent_compliances(field, self.config((900, 300)))
        np.testing.assert_allclose(j, 290.8835251, rtol=2e-6)
