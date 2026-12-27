"""Tensor operations for the legacy ENDR volume constraints."""

import torch
from torch import autograd

from .. import filters


class FindRootFunction(autograd.Function):
    @staticmethod
    def forward(ctx, x, y, average, lower_bound, upper_bound, tolerance=1e-12, max_iterations=128, projection=None):
        """
        Implicitly solve f(x,y)=0 for y(x) using binary search where f = lambda x, y: projection(x + y).mean() - average
        Assumes that y is a scalar and f(x,y) is monotonic in y.

        :param ctx: pytorch context manager
        """

        step = 0
        while (step < max_iterations) and (upper_bound - lower_bound >= tolerance):
            y = 0.5 * (lower_bound + upper_bound)
            if (projection(x + y).mean() - average) > 0:
                upper_bound = y
            else:
                lower_bound = y
            step = step + 1

        y = 0.5 * (lower_bound + upper_bound)

        y = y.clone().detach().requires_grad_(True)
        x = x.clone().detach().requires_grad_(True)
        average = torch.tensor([average]).to(x.device)
        if x.device.type == "cpu":
            average = average.float()

        # pytorch enforces no grad in forward and backward
        with torch.set_grad_enabled(True):
            f = projection(x + y).mean() - average
        dfdx = autograd.grad(f, x)[0].detach()
        with torch.set_grad_enabled(True):  # TODO: currently retain_graph does not work
            f = projection(x + y).mean() - average
        dfdy = autograd.grad(f, y)[0].detach()

        ctx.save_for_backward(x.detach(), y.detach(), average, dfdx, dfdy)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        x, y, average, dfdx, dfdy = ctx.saved_tensors

        # we are looking for
        ## dfdx = -1
        ## dfdy = 2*y where y is from forward = 1.4142
        ## grad = - dfdx / dfdy
        return -dfdx / dfdy * grad_output, None, None, None, None, None, None, None


# instantiate above class for following method
find_root = FindRootFunction.apply


def physical_density(x, maxVolume):
    """
    Computes physical densities x from predicted logit densities x_hat (input ``x``)

    :param x: Input density logits (unconstrainted)
    :param maxVolume: Maximum amount of volume
    :return: Constrainted ``x`` which satisfies volume constraint given by ``maxVolume`` with same shape as ``x``
    """

    x = sigmoid_with_constrained_mean(x, maxVolume)
    return x


def sigmoid_with_constrained_mean(x, average, projection=torch.sigmoid):
    """
    Satisfy reduction constraint by pushing average of input x toward input argument ``average``
    In this method, sigmoid of input is satisfied.

    :param x: Constrained input tensor
    :param average: The constaint value
    :param projection: Function as the projection of values to binary (``torch.sigmoid`` here)
    :return: Satisfied version of input ``x``
    """

    # f = lambda x, y: torch.sigmoid(x + y).mean() - average
    lower_bound = logit(average) - torch.max(x)
    upper_bound = logit(average) - torch.min(x)
    y = 0.5 * (lower_bound + upper_bound)
    b = find_root(x, y, average, lower_bound, upper_bound, 1e-12, 128, projection)
    return projection(x + b)


def projection_filter_with_constrained_mean(x, average, projection=None):
    """
    Satisfy reduction constraint by pushing average of input x toward input argument ``average``
    In this method, sigmoid of input is satisfied.

    :param x: Constrained input tensor
    :param average: The constaint value
    :param beta: Beta hyperparameter of projection filter (higher ``beta``, closer to step function)
    :param projection: Function as the projection of values to binary (``filters.ProjectionFilter()`` here)
        use ``ProjectionFilter(beta, normalized=False)`` to prevent positive definitness error
    :return: Satisfied version of input ``x``
    """

    if projection is None:
        # The legacy helper constructed the default filter and discarded it.
        projection = filters.ProjectionFilter(beta=1, device=x.device)

    lower_bound = logit(average) - torch.max(x)
    upper_bound = logit(average) - torch.min(x)
    y = 0.5 * (lower_bound + upper_bound)
    b = find_root(x, y, average, lower_bound, upper_bound, 1e-12, 128, projection)
    return projection(x + b)


def logit(p):
    p = torch.clamp(p, 0, 1)
    return torch.log(p) - torch.log1p(-p)


# wrapper around all volume constraint satisfaction methods
def satisfy_volume_constraint(density, max_volume, compliance_loss=None,
                              mode='constrained_sigmoid', scaler_mode='clip', constant=500., **kwargs):
    """
    Soft/Hard methods to satisfy volume constraint during training

    :return: A tuple of (density, volume_loss)
    """

    # even though density is now on CPU, but because of following two line, operation will happen on GPU (does not matter actually)
    current_volume = torch.zeros_like(max_volume).fill_(torch.mean(density))
    zero_tensor = torch.zeros_like(max_volume)

    if mode == 'constrained_sigmoid':
        # google method
        return sigmoid_with_constrained_mean(x=density, average=max_volume, projection=torch.sigmoid)

    elif mode == 'constrained_projection':
        # default voxelfem binarization method: recommended (even in case of default values)
        projection = kwargs['projection'] if 'projection' in kwargs else None
        density = projection_filter_with_constrained_mean(x=density, average=max_volume, projection=projection)
        return density

    elif mode == 'add_mean':
        # enforces volume constaint **equality** by computing difference between current volume and desired volume
        volume_loss = torch.abs(current_volume - max_volume)
        scaler = compute_volume_loss_scaler(compliance_loss=compliance_loss, volume_loss=volume_loss,
                                            mode=scaler_mode, constant=constant)
        return volume_loss * scaler

    elif mode == 'one_sided_max':
        # enforces volume constraint **inequality** ``max(V - V_max)^2``
        volume_loss = torch.maximum(current_volume - max_volume, zero_tensor) ** 2
        scaler = compute_volume_loss_scaler(compliance_loss=compliance_loss, volume_loss=volume_loss,
                                            mode=scaler_mode, constant=constant)
        return volume_loss * scaler

    elif mode == 'maxed_barrier':
        # enforces volume constraint **inequality** ``max(-log(1 + V_max + eps - x), 0)``
        eps = 1e-7
        volume_loss = torch.maximum(-torch.log(1 + max_volume + eps - current_volume), zero_tensor)
        scaler = compute_volume_loss_scaler(compliance_loss=compliance_loss, volume_loss=volume_loss,
                                            mode=scaler_mode, constant=constant)
        return volume_loss * scaler

    elif mode == 'thresholded_barrier':
        # enforces volume constraint **inequality** ``min(log(a / (V_max - V), 0)^2`` where ``a`` is activation threshold
        eps = 1e-7
        a = 1 + max_volume + eps - current_volume if current_volume <= max_volume else 1.
        volume_loss = torch.log(a / (1 + max_volume + eps - current_volume)) ** 2
        scaler = compute_volume_loss_scaler(compliance_loss=compliance_loss, volume_loss=volume_loss,
                                            mode=scaler_mode, constant=constant)
        return volume_loss * scaler


def compute_volume_loss_scaler(compliance_loss, volume_loss, mode='clip', constant=500.):
    """
    As volume constraint loss is much smaller in the begining, we add a scaler as a weight to increase/decrease its value


    :param compliance_loss: Compliance loss for given density
    :param volume_loss: Volume loss for given density

    :param mode: A heuristic that changes ``scaler``
    :param constant: Used for ``mode='clip'``

    :return: A scaler as the weight for `volume_loss` in weighted sum `compliance_loss + scaler * volume_loss`
    """
    with torch.no_grad():
        scaler = compliance_loss / volume_loss

        if mode == 'clip':
            if scaler >= constant:
                scaler = torch.clamp_max(scaler, max=constant)
                return scaler
            else:
                return scaler
        elif mode == 'equalize':
            return scaler


def is_hard_volume_constraint(mode):
    """Return whether the selected method constrains density directly."""
    if mode in ("constrained_sigmoid", "constrained_projection"):
        return True
    if mode in ("add_mean", "one_sided_max", "maxed_barrier", "thresholded_barrier"):
        return False
    raise ValueError(f'The mode "{mode}" does not exist')


# Existing evaluation scripts use the historical spelling.
type_of_volume_constaint_satisfier = is_hard_volume_constraint
