"""Voxel OC and L-BFGS loops using the bundled native optimizer."""

from dataclasses import dataclass
import sys
import time

import numpy as np

from ..fem.compliance import compute_binary_compliance_loss
from ..fem.solver import configure_multigrid, create_compliance_problem, prepare_bindings


@dataclass
class VoxelSolution:
    simulator: object
    compliance: float
    binary_compliance: float
    history: list
    steps: int


def optimize_voxels(problem, config, *, multigrid_levels, initial=None, save_step=None):
    """Optimize on an already resolved problem definition.

    Pass a flattened or grid-shaped CPU tensor as the initial design, or use
    the uniform material fraction from the problem. The optional callback
    receives the native simulator and zero-based OC step before each update
    that is selected for export.
    """
    started = time.perf_counter()
    prepare_bindings()
    import pyVoxelFEM
    from ipopt_helpers import initializeIpoptProblem, problemObjectWrapper

    grid = tuple(problem["gridDimensions"])
    volume = problem["maxVolume"][0]
    filters = [pyVoxelFEM.SmoothingFilter(), pyVoxelFEM.ProjectionFilter()]
    # The voxel baseline historically fixes the solid and void moduli.
    material = dict(problem, E0=1, Emin=1e-4)
    simulator, top, objective = create_compliance_problem(
        material, grid, volume, multigrid_levels, filters
    )
    if config.radius != 1:
        filters[0].radius = config.radius
    if config.optimizer == "LBFGS":
        native_optimizer, wrapper = initializeIpoptProblem(top)
    else:
        wrapper = problemObjectWrapper(top)
    if config.adaptive_filtering is not None:
        (wrapper.beta_interval, wrapper.beta_scaler,
         wrapper.radius_interval, wrapper.radius_scaler) = config.adaptive_filtering
    if initial is not None:
        top.setVars(initial.numpy().astype(np.float64).flatten())
    initial_density = simulator.getDensities()
    if multigrid_levels is not None:
        configure_multigrid(objective)

    history = wrapper.history.objective
    if config.optimizer == "OC":
        optimizer = pyVoxelFEM.OCOptimizer(top)
        top.setVars(simulator.getDensities())
        steps = _run_oc(config, simulator, top, optimizer, history, save_step, started)
    else:
        native_optimizer.addOption("print_level", 0)
        native_optimizer.addOption(b"sb", b"yes")
        native_optimizer.addOption("max_iter", config.iterations)
        native_optimizer.addOption("tol", 1e-7)
        native_optimizer.solve(initial_density)
        steps = len(history)

    binary = compute_binary_compliance_loss(simulator.getDensities(), None, top)
    return VoxelSolution(simulator, 2.0 * top.evaluateObjective(), binary, history, steps)


def _run_oc(config, simulator, top, optimizer, history, save_step, started):
    checkpoint_interval = max(1, config.iterations // 10)
    step_started = 0
    steps = 0
    target = config.target_compliance
    for index in range(config.iterations):
        elapsed = time.perf_counter() - step_started
        compliance = 2.0 * top.evaluateObjective()
        history.append(compliance)
        sys.stderr.write(
            f"Total Steps: {index}, Runtime: {elapsed:.1f}, Compliance loss {compliance:.6f}\n"
        )
        if target is not None and compliance <= target:
            break
        if save_step is not None and (index + 1) % checkpoint_interval == 0:
            save_step(simulator, index)
        step_started = time.perf_counter()
        optimizer.step()
        steps += 1

    if target is not None:
        compliance = 2.0 * top.evaluateObjective()
        status = "reached" if compliance <= target else "unreached"
        sys.stderr.write(
            f"OC target {status} in {time.perf_counter() - started:.3f} s from solver setup, "
            f"compliance {compliance:.6f}, target {target:.6f}\n"
        )
    return steps
