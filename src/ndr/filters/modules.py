"""Density filters with configurable parameters."""

import torch
from torch import nn

from . import functional


class ProjectionFilter(nn.Module):
    """
    A projection filter as a binarizer filter where higher ``beta`` pushed the filter more binary (step function)
      that computes ``0.5 * tanh(beta * x) + 0.5`` or its ``normalized`` variant.
    """
    def __init__(self, beta=1, normalized=False, device=None):
        super().__init__()
        self.normalized = normalized
        if device is None and torch.cuda.is_available():
            device = "cuda"
        self.register_buffer("beta", torch.tensor([float(beta)], device=device), persistent=False)

    def forward(self, x):
        return functional.projection_filter(x, self.beta, self.normalized)

    def update_params(self, scaler):
        self.beta = self.beta * scaler

    def reset_params(self, beta=1):
        self.beta = torch.tensor([float(beta)], device=self.beta.device)


class SmoothingFilter(nn.Module):
    """
    A box filter as a smoothing filter with ``reflect`` padding and ``kernel_size = radius * 2 + 1``
    """
    def __init__(self, radius=1):
        super().__init__()
        self.radius = radius

    def forward(self, x):
        return functional.smoothing_filter(x, self.radius)

    def update_params(self, scaler):
        self.radius = self.radius * scaler

    def reset_params(self, radius=1):
        self.radius = radius


class GaussianSmoothingFilter(nn.Module):
    """
    A Gaussian filter as a smoothing filter with ``reflect`` padding and corresponding ``kernel_size = floor(6 * sigma)``.
    """
    def __init__(self, sigma=1):
        super().__init__()
        self.sigma = sigma
        self.kernel_size = self.compute_kernel_size(sigma)
        if sigma == 1:
            self.kernel_size = 5

    def forward(self, x):
        return functional.gaussian_filter(x, self.sigma, kernel_size=self.kernel_size)

    def update_params(self, scaler):
        self.sigma = self.sigma * scaler
        self.kernel_size = self.compute_kernel_size(self.sigma)

    def reset_params(self, sigma=1):
        self.sigma = sigma
        self.kernel_size = self.compute_kernel_size(sigma)

    def compute_kernel_size(self, sigma):
        return functional.gaussian_kernel_size(sigma)
