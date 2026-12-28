"""Public voxel topology optimization entry point."""

from .config import VoxelConfig
from ..io.results import VoxelResult


def run_voxel(config: VoxelConfig, output_dir) -> VoxelResult:
    """Run the native voxel baseline and write its result and visualizations."""
    from ._voxel_run import run

    return run(config, output_dir)
