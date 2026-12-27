"""Set up a voxel experiment and save the native optimizer's output."""

from dataclasses import replace
from functools import partial
import sys
import time

import numpy as np

from .voxel_solver import optimize_voxels
from ..io._artifacts import VoxelArtifacts
from ..problems import resolve_problem
from ..fem.solver import configure_threads


def run(config, output_dir):
    sys.stderr.write(f"Experiment ID: {config.run_id}\n")
    configure_threads()
    started = time.perf_counter()
    problem = resolve_problem(config)
    if config.adaptive_filtering is None:
        config = replace(config, adaptive_filtering=tuple(problem["adaptive_filtering"][:-2]))
    sys.stderr.write(f"adaptive filtering configs: {config.adaptive_filtering}\n")
    artifacts = VoxelArtifacts(output_dir, config, problem)
    sys.stderr.write(f"image path: {artifacts.images}/, loss path: {artifacts.loss}/\n")
    sys.stderr.write(f"VoxelFEM problem configs: {problem}\n")
    sys.stderr.write(f"Multigrid levels: {config.multigrid_levels}\n")
    np.random.seed(problem["seed"])

    grid = "x".join(map(str, problem["gridDimensions"]))
    title = (
        f"{config.run_id}_voxelfem_optim-{config.optimizer}_{grid}_{config.iterations}_"
        f"{problem['problem_name']}_Vol{problem['maxVolume'][0]}"
    )
    save_step = partial(_save_step, artifacts, title)
    solution = optimize_voxels(
        problem, config, multigrid_levels=config.multigrid_levels or None, save_step=save_step
    )
    density = solution.simulator.getDensities()
    sys.stderr.write(
        f"Final step, Compliance loss {solution.compliance:.6f}, "
        f"Binary Compliance loss {solution.binary_compliance:.6f}, Volume {density.mean():.7f}\n"
    )
    result = artifacts.finish(solution, density, title)
    sys.stderr.write(f"\nOverall runtime: {time.perf_counter() - started}\n")
    return result


def _save_step(artifacts, title, simulator, step):
    artifacts.save_density(simulator, f"{title}_iter{step}")
