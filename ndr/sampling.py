"""Evaluate saved ENDR checkpoints without a topology optimization solver."""

import json
from pathlib import Path


def sample(checkpoint, grid, *, volume_method=None, target_volume=None):
    """Sample a repository checkpoint on a new grid and return its density.

    2D densities use image order (height, width). Legacy checkpoints default to
    the soft volume method unless the caller provides their training settings.
    """
    import numpy as np
    import torch

    from .checkpoints import read_checkpoint, restore_model
    from .geometry import coordinate_domain, get_mgrid
    from .models import MLP
    from .volume import is_hard_volume_constraint

    grid = tuple(grid)
    if len(grid) not in (2, 3) or any(type(axis) is not int or axis < 1 for axis in grid):
        raise ValueError("grid must have two or three positive integer dimensions")
    checkpoint = Path(checkpoint)
    manifest = checkpoint.with_name("result.json")
    if manifest.is_file():
        payload = json.loads(manifest.read_text())
        if Path(payload["checkpoint"]).name == checkpoint.name:
            if volume_method is None:
                volume_method = payload["settings"]["volume_method"]
            if target_volume is None:
                target_volume = payload["problem"]["maxVolume"][0]
    method = volume_method or "maxed_barrier"
    hard_volume = is_hard_volume_constraint(method)
    if hard_volume and target_volume is None:
        raise ValueError("the hard volume method requires the training volume target")

    weights = read_checkpoint(checkpoint)
    frequencies = weights["B"]
    embedding_size, dimensions = frequencies.shape
    if len(grid) != dimensions:
        raise ValueError("grid dimensionality differs from the saved model")
    state = weights["model_state_dict"]
    linear_weights = [value for name, value in state.items() if name.endswith(".weight")]
    model = MLP(
        in_features=dimensions, n_neurons=linear_weights[0].shape[0],
        n_layers=len(linear_weights), embedding_size=embedding_size, scale=weights["scale"],
        output_act=None if hard_volume else torch.nn.Sigmoid(), device="cpu",
    )
    restore_model(model, weights)
    model.eval()
    with torch.no_grad():
        coords = get_mgrid(grid, coordinate_domain(grid))
        density = model(coords).reshape(grid)
        if hard_volume:
            from .constraints import VolumeConstraint

            density = VolumeConstraint(method, torch.tensor([target_volume]), None).physical_density(density)
    field = density.numpy()
    return (field.T if len(grid) == 2 else field).astype(np.float64)
