"""Locate packaged problem assets and the separately built FEM checkout."""

import os
from pathlib import Path


_ASSETS = Path(__file__).resolve().parent


def problem_path(path):
    """Resolve a JSON path or a bundled identifier such as 2d/bridge.json."""
    path = Path(path)
    if path.is_absolute() or path.is_file():
        return path
    if path.parts[:1] == ("problems",):
        return (_ASSETS / "definitions").joinpath(*path.parts[1:])
    bundled = _ASSETS / "definitions" / path
    return bundled if bundled.is_file() else path


def voxelfem_root():
    """Locate the bundled VoxelFEM tree for native operations."""
    configured = os.environ.get("NDR_VOXELFEM_ROOT")
    if configured:
        directory = Path(configured).expanduser().resolve()
        if (directory / "python" / "helpers").is_dir():
            return directory
        raise ImportError(f"NDR_VOXELFEM_ROOT does not point to a VoxelFEM tree: {directory}")
    for parent in _ASSETS.parents:
        directory = parent / "VoxelFEM"
        if (directory / "python" / "helpers").is_dir():
            return directory
    raise ImportError("Set NDR_VOXELFEM_ROOT to the built VoxelFEM directory from this repository")


def resolve_asset(path, base_dir=None):
    """Resolve an asset from a problem definition and its directory."""
    path = Path(path)
    if path.is_absolute():
        return path
    if path.parts[:1] == ("VoxelFEM",):
        return voxelfem_root().joinpath(*path.parts[1:])
    if base_dir is not None:
        beside_problem = Path(base_dir) / path
        if beside_problem.is_file():
            return beside_problem.resolve()
    if path.is_file():
        return path.resolve()
    if path.parts[:1] == ("bcs",):
        return _ASSETS / path
    return path.resolve()
