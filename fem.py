import numpy as np

import sys, time

from ndr.compliance import VoxelFEMFunction
from ndr.models.initialization import init_homogeneous_
from ndr.solver import prepare_bindings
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

prepare_bindings()
import pyVoxelFEM  # type: ignore
from ipopt_helpers import initializeTensorProductSimulator, problemObjectWrapper, initializeIpoptProblem  # type: ignore


def ground_truth_topopt(MATERIAL_PATH, BC_PATH, orderFEM, 
                        domainCorners, gridDimensions, SIMPExponent,
                        maxVolume, optimizer, multigrid_levels,
                        use_multigrid=True, adaptive_filtering=[1, 1, 1, 1],
                        max_iter=100, init=None, obj_history=False, filter_radius=1,
                        target_compliance=None, **kwargs):

    start_time = time.perf_counter()
    # Visualization/saving
    title=kwargs['title']
    log_image_path = kwargs['log_image_path']
    log_densities_path = kwargs['log_densities_path']
    
    E0 = 1
    Emin = 1e-4  # TODO

    constraints = [pyVoxelFEM.TotalVolumeConstraint(maxVolume)]
    filters = [
        pyVoxelFEM.SmoothingFilter(),
        pyVoxelFEM.ProjectionFilter(),
    ]
    uniformDensity = maxVolume
    tps = initializeTensorProductSimulator(
        orderFEM, domainCorners, gridDimensions, uniformDensity, E0, Emin, SIMPExponent, MATERIAL_PATH, BC_PATH)
    if use_multigrid:
        objective = pyVoxelFEM.MultigridComplianceObjective(tps.multigridSolver(multigrid_levels))
    else:
        objective = pyVoxelFEM.ComplianceObjective(tps)                                    
    top = pyVoxelFEM.TopologyOptimizationProblem(tps, objective, constraints, filters)
    if filter_radius != 1:
        filters[0].radius = filter_radius
    if optimizer == 'LBFGS':
        nonLinearProblem, problemObj = initializeIpoptProblem(top)
    else:
        problemObj = problemObjectWrapper(top)
    
    # for filt in filters:
    #     if isinstance(filt, pyVoxelFEM.SmoothingFilter):
    #         filt.radius = 5

    # add adaptive filtering
    if adaptive_filtering is not None:
        problemObj.beta_interval, problemObj.beta_scaler, problemObj.radius_interval, problemObj.radius_scaler = adaptive_filtering
    
    if init is None:
        x0 = tps.getDensities()
    else:
        init = init.numpy().astype(np.float64)
        top.setVars(init.flatten())
        x0 = tps.getDensities()
    
    if use_multigrid:
        # Configure multigrid objective
        objective.tol = 1e-4  # TODO
        objective.mgIterations = 1
        objective.fullMultigrid = True
        objective.zeroInit = False  # TODO
        objective.mgSmoothingIterations = 2  # TODO

    if optimizer == 'OC':        
        oco = pyVoxelFEM.OCOptimizer(top)
        top.setVars(tps.getDensities())
        ckp_step = max(1, max_iter // 10)
        iter_start_time = 0
        for idx in range(max_iter):
            iter_time = time.perf_counter() - iter_start_time
            objective_value = 2.0 * top.evaluateObjective()
            problemObj.history.objective.append(objective_value)
            sys.stderr.write('Total Steps: {:d}, Runtime: {:.1f}, Compliance loss {:.6f}\n'.format(idx, iter_time, objective_value))
            if target_compliance is not None and objective_value <= target_compliance:
                break
            if (idx+1) % ckp_step == 0:
                title_ = '{}_iter{}'.format(title, idx)
                utils.save_for_interactive_vis(tps, gridDimensions, title_, True, path=log_image_path)
                utils.save_densities(tps.getDensities() if len(orderFEM) == 2 else tps,
                                     gridDimensions, title_, True, False, path=log_densities_path)
            iter_start_time = time.perf_counter()
            oco.step()

        if target_compliance is not None:
            compliance = 2.0 * top.evaluateObjective()
            status = 'reached' if compliance <= target_compliance else 'unreached'
            sys.stderr.write(
                'OC target {} in {:.3f} s from solver setup, compliance {:.6f}, target {:.6f}\n'.format(
                    status, time.perf_counter() - start_time, compliance, target_compliance))

    elif optimizer == 'LBFGS':
        nonLinearProblem.addOption('print_level', 0)
        nonLinearProblem.addOption(b'sb', b'yes')
        nonLinearProblem.addOption('max_iter', max_iter)
        nonLinearProblem.addOption('tol', 1e-7)

        x0, _ = nonLinearProblem.solve(x0)
    else:
        raise ValueError('Optimizer {} is unknown or not implemented.'.format(optimizer))
    x0 = tps.getDensities()
    binary_objective = utils.compute_binary_compliance_loss(density=x0, loss_engine=None, top=top)

    if obj_history is False:
        return (tps if len(orderFEM) == 3 else tps.getDensities(), 
                2.0 * top.evaluateObjective(), binary_objective)
    else:
        return (tps if len(orderFEM) == 3 else tps.getDensities(),
                2.0 * top.evaluateObjective(), binary_objective, problemObj.history.objective)


def homogeneous_init(model, constant):
    """Initialize an ENDR model through the historical Python entry point."""
    init_homogeneous_(model, constant)
    sys.stderr.write(f"Homogenization has been applied on model with constant value: {constant}\n")
