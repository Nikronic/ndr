"""Initialization for the near-uniform ENDR starting field."""

from torch import nn


def init_homogeneous_(model, bias):
    """Apply the legacy small-weight initialization to narrow linear layers."""
    def initialize_layer(layer):
        if "Linear" in layer.__class__.__name__ and (
            1 in layer.weight.shape or 2 in layer.weight.shape
        ):
            nn.init.normal_(layer.weight, 0.0, 0.0001)
            nn.init.constant_(layer.bias, bias)

    return model.apply(initialize_layer)
