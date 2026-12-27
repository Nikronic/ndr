"""Stateless operations shared by coordinate models."""

import math

import torch


def fourier_features(coordinates, frequencies, amplitudes=None):
    """Project coordinates into sine and cosine features in legacy order."""
    phase = (2. * math.pi * coordinates) @ frequencies.T
    sine, cosine = torch.sin(phase), torch.cos(phase)
    if amplitudes is not None:
        sine, cosine = amplitudes * sine, amplitudes * cosine
    return torch.cat((sine, cosine), dim=-1)
