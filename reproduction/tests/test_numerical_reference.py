"""Manually run these checks with the historical Python and VoxelFEM environment."""

import csv
import json
from pathlib import Path
import unittest

import numpy as np

from reproduction import check_gradient, report, upsample
from reproduction.verify_figure2 import PAPER_COMPLIANCE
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
        with (REFERENCE / "figure2-metrics.csv").open() as stream:
            metrics = {int(row["sigma"]): row for row in csv.DictReader(stream)}
        self.assertEqual(set(metrics), set(PAPER_COMPLIANCE))
        with np.load(REFERENCE / "figure2-fields.npz") as reference:
            for sigma, row in metrics.items():
                with self.subTest(sigma=sigma):
                    run = row["run"]
                    field = reference[run]
                    j, _ = report.independent_compliances(field, self.config((300, 100)))
                    np.testing.assert_allclose(j, float(row["verified_J"]), rtol=2e-6)
                    generated = upsample.sample_neural_field(
                        run, (300, 100), checkpoint=REFERENCE / "checkpoints" / f"{run}.pt")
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
