"""Python integration with the bundled VoxelFEM bindings."""

import os
import sys

from ..problems import resolve_asset
from ..problems._assets import voxelfem_root


def prepare_bindings():
    """Expose the bundled bindings and their Python helpers."""
    directory = voxelfem_root() / "python"
    for path in (directory, directory / "helpers"):
        if str(path) not in sys.path:
            sys.path.append(str(path))


def configure_threads():
    import psutil

    prepare_bindings()
    # MeshFEM initializes the path containing its parallelism extension.
    from MeshFEM import parallelism

    threads = int(os.environ.get("MESHFEM_NUM_THREADS", psutil.cpu_count(logical=False)))
    parallelism.set_max_num_tbb_threads(threads)
    parallelism.set_gradient_assembly_num_threads(min(threads, 8))


def create_compliance_problem(problem, grid, volume, multigrid_levels, filters=(), *,
                              tune_multigrid=False):
    """Build the common native problem using the caller's filters and solver."""
    prepare_bindings()
    import pyVoxelFEM
    from ipopt_helpers import initializeTensorProductSimulator

    constraints = [pyVoxelFEM.TotalVolumeConstraint(volume)]
    simulator = initializeTensorProductSimulator(
        problem["orderFEM"], problem["domainCorners"], grid, volume,
        problem["E0"], problem["Emin"], problem["SIMPExponent"],
        str(resolve_asset(problem["MATERIAL_PATH"])),
        str(resolve_asset(problem["BC_PATH"])),
    )
    if multigrid_levels is not None:
        objective = pyVoxelFEM.MultigridComplianceObjective(
            simulator.multigridSolver(multigrid_levels)
        )
        if tune_multigrid:
            configure_multigrid(objective)
    else:
        objective = pyVoxelFEM.ComplianceObjective(simulator)
    top = pyVoxelFEM.TopologyOptimizationProblem(simulator, objective, constraints, list(filters))
    return simulator, top, objective


def configure_multigrid(objective):
    objective.tol = 1e-4
    objective.mgIterations = 1
    objective.fullMultigrid = True
    objective.zeroInit = False
    objective.mgSmoothingIterations = 2


def compliance_problem(problem, grid, volume, multigrid_levels):
    """Build the unfiltered compliance problem used by ENDR."""
    levels = multigrid_levels if multigrid_levels > 0 else None
    simulator, top, _ = create_compliance_problem(problem, grid, volume, levels, tune_multigrid=True)
    return simulator, top
