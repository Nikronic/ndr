"""Python integration with the bundled VoxelFEM bindings."""

import os
import sys

from .config import ROOT, repository_path


def prepare_bindings():
    """Expose the bundled bindings and their Python helpers."""
    directory = ROOT / "VoxelFEM" / "python"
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


def compliance_problem(problem, grid, volume, multigrid_levels):
    """Build the simulator and unfiltered compliance problem used by ENDR."""
    prepare_bindings()
    import pyVoxelFEM
    from ipopt_helpers import initializeTensorProductSimulator

    constraints = [pyVoxelFEM.TotalVolumeConstraint(volume)]
    simulator = initializeTensorProductSimulator(
        problem["orderFEM"], problem["domainCorners"], grid, volume,
        problem["E0"], problem["Emin"], problem["SIMPExponent"],
        str(repository_path(problem["MATERIAL_PATH"])),
        str(repository_path(problem["BC_PATH"])),
    )
    if multigrid_levels > 0:
        objective = pyVoxelFEM.MultigridComplianceObjective(
            simulator.multigridSolver(multigrid_levels)
        )
        objective.tol = 1e-4
        objective.mgIterations = 1
        objective.fullMultigrid = True
        objective.zeroInit = False
        objective.mgSmoothingIterations = 2
    else:
        objective = pyVoxelFEM.ComplianceObjective(simulator)
    return simulator, pyVoxelFEM.TopologyOptimizationProblem(simulator, objective, constraints, [])
