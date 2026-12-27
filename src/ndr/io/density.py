"""Compatibility I/O for the repository's 2D NumPy density exports."""

from pathlib import Path

import numpy as np


def read_legacy_density(path):
    """Return a positive density array in image order (height, width)."""
    return -np.load(path, allow_pickle=False)


def write_legacy_density(path, density, grid):
    """Encode x-first solver densities in the legacy negative image format."""
    with Path(path).open("wb") as stream:
        np.save(stream, -np.asarray(density).reshape(grid).T, allow_pickle=False)
