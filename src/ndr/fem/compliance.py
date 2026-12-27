"""PyTorch compliance operations against a supplied solver problem."""

import sys

import numpy as np
import torch


class VoxelFEMFunction(torch.autograd.Function):
    """Keep ENDR's historical full objective and native gradient convention."""

    @staticmethod
    def forward(ctx, densities, problem):
        problem.setVars(densities.numpy().astype(np.float64))
        objective = 2.0 * problem.evaluateObjective()
        gradient = torch.from_numpy(problem.evaluateObjectiveGradient().astype(np.float32))
        ctx.save_for_backward(gradient)
        return torch.tensor(objective).float()

    @staticmethod
    def backward(ctx, grad_output):
        (gradient,) = ctx.saved_tensors
        return gradient * grad_output, None


def compute_binary_compliance_loss(density, loss_engine, top):
    """Score a 0.5-thresholded field using the caller's compliance path."""
    if loss_engine is None:
        original_vars = top.getVars()
        binary = (density > 0.5) * 1.
        try:
            top.setVars(binary.astype(np.float64))
            objective = 2.0 * top.evaluateObjective()
        finally:
            top.setVars(original_vars)
        value = objective
        volume = binary.mean()
    else:
        binary = ((density > 0.5).float() * 1.).cpu()
        objective = loss_engine(binary.flatten(), top)
        value = objective.detach().numpy()
        volume = binary.mean().numpy()
    sys.stderr.write(
        f'Compliance loss of binary densities for "{binary.shape}": {value}, b-vol={volume:.7f}\n'
    )
    return objective
