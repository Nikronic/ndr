"""Verify the bundled compliance sensitivity and the historical PyTorch wrapper."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ndr.fem import VoxelFEMFunction
from ndr.fem.solver import prepare_bindings
from ndr.problems import problem_path, resolve_asset

prepare_bindings()
import pyVoxelFEM
from ipopt_helpers import initializeTensorProductSimulator


def main():
    config = json.loads(problem_path("2d/mbb_beam.json").read_text())
    volume = config["maxVolume"][0]
    simulator = initializeTensorProductSimulator(
        config["orderFEM"], config["domainCorners"], [24, 8], volume,
        config["E0"], config["Emin"], config["SIMPExponent"],
        str(resolve_asset(config["MATERIAL_PATH"])), str(resolve_asset(config["BC_PATH"])),
    )
    objective = pyVoxelFEM.ComplianceObjective(simulator)
    problem = pyVoxelFEM.TopologyOptimizationProblem(simulator, objective, [], [])
    densities = np.full(24 * 8, volume)
    direction = np.random.RandomState(88).normal(size=densities.size)
    direction /= np.linalg.norm(direction)
    epsilon = 1e-4

    problem.setVars(densities + epsilon * direction)
    upper = problem.evaluateObjective()
    problem.setVars(densities - epsilon * direction)
    lower = problem.evaluateObjective()
    finite_difference = (upper - lower) / (2 * epsilon)

    problem.setVars(densities)
    native = problem.evaluateObjectiveGradient() @ direction
    inputs = torch.tensor(densities, dtype=torch.float64, requires_grad=True)
    reported_compliance = VoxelFEMFunction.apply(inputs, problem)
    reported_compliance.backward()
    wrapper = inputs.grad.numpy() @ direction
    print(json.dumps({
        "finite_difference_native_half_compliance": finite_difference,
        "native_gradient": native,
        "finite_difference_reported_compliance": 2 * finite_difference,
        "wrapper_gradient": wrapper,
        "wrapper_to_reported_derivative_ratio": wrapper / (2 * finite_difference),
    }, indent=2))
    np.testing.assert_allclose(native, finite_difference, rtol=1e-5)
    np.testing.assert_allclose(wrapper, native, rtol=1e-5)


if __name__ == "__main__":
    main()
