"""Tensor operations for density filters."""

import kornia
import numpy as np
import torch


def projection_filter(x, beta, normalized=False):
    if not isinstance(beta, torch.Tensor):
        beta = float(beta)
    beta = torch.as_tensor(beta, device=x.device).reshape(1)
    if normalized:
        return 0.5 * (torch.tanh(0.5 * beta) + torch.tanh(beta * (x))) / torch.tanh(0.5 * beta)
    else:
        return 0.5 * torch.tanh(beta * (x)) + 0.5


def smoothing_filter(x, radius):
    return kornia.box_blur(input=x.unsqueeze(0).unsqueeze(0), kernel_size=(radius*2+1, radius*2+1),
                           border_type='reflect', normalized=True).squeeze(0).squeeze(0)


def gaussian_kernel_size(sigma):
    kernel_size = np.floor(6 * sigma)
    if kernel_size % 2 == 0:
        kernel_size = kernel_size - 1
    return int(kernel_size)


def gaussian_filter(x, sigma, *, kernel_size=None):
    if kernel_size is None:
        kernel_size = gaussian_kernel_size(sigma)
    return kornia.gaussian_blur2d(input=x.unsqueeze(0).unsqueeze(0), kernel_size=(kernel_size, kernel_size),
                                  sigma=(sigma, sigma), border_type='reflect').squeeze(0).squeeze(0)
