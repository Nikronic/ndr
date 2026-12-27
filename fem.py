import sys

from ndr.compliance import VoxelFEMFunction
from ndr.models.initialization import init_homogeneous_
from ndr.volume import (
    FindRootFunction,
    compute_volume_loss_scaler,
    find_root,
    logit,
    physical_density,
    projection_filter_with_constrained_mean,
    satisfy_volume_constraint,
    sigmoid_with_constrained_mean,
    type_of_volume_constaint_satisfier,
)
import utils


def ground_truth_topopt(MATERIAL_PATH, BC_PATH, orderFEM,
                        domainCorners, gridDimensions, SIMPExponent,
                        maxVolume, optimizer, multigrid_levels,
                        use_multigrid=True, adaptive_filtering=(1, 1, 1, 1),
                        max_iter=100, init=None, obj_history=False, filter_radius=1,
                        target_compliance=None, **kwargs):
    """Compatibility entry point for callers that supply native problem settings."""
    from ndr._voxel import optimize
    from ndr.config import VoxelConfig

    problem = {
        "MATERIAL_PATH": MATERIAL_PATH, "BC_PATH": BC_PATH,
        "orderFEM": orderFEM, "domainCorners": domainCorners,
        "gridDimensions": list(gridDimensions), "SIMPExponent": SIMPExponent,
        "maxVolume": [maxVolume],
    }
    config = VoxelConfig(
        problem=kwargs.get("title", "voxel"), iterations=max_iter,
        optimizer=optimizer, radius=filter_radius, adaptive_filtering=adaptive_filtering,
        target_compliance=target_compliance,
    )
    title = kwargs["title"]
    images = kwargs["log_image_path"]
    densities = kwargs["log_densities_path"]

    def save_step(simulator, index):
        filename = f"{title}_iter{index}"
        field = simulator.getDensities() if len(orderFEM) == 2 else simulator
        utils.save_for_interactive_vis(simulator, gridDimensions, filename, True, path=images)
        utils.save_densities(field, gridDimensions, filename, True, False, path=densities)

    result = optimize(
        problem, config, multigrid_levels=multigrid_levels if use_multigrid else None,
        initial=init, save_step=save_step,
    )
    field = result.simulator if len(orderFEM) == 3 else result.simulator.getDensities()
    values = (field, result.compliance, result.binary_compliance)
    return (*values, result.history) if obj_history else values


def homogeneous_init(model, constant):
    """Initialize an ENDR model through the historical Python entry point."""
    init_homogeneous_(model, constant)
    sys.stderr.write(f"Homogenization has been applied on model with constant value: {constant}\n")
