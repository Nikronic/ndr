"""Load problem data and apply per-run overrides."""

import json
from pathlib import Path

from ._assets import problem_path, resolve_asset


def resolve_problem(config):
    """Load a problem JSON and apply run-level mesh and volume overrides."""
    source = problem_path(config.problem).resolve()
    problem = json.loads(source.read_text())
    for key in ("MATERIAL_PATH", "BC_PATH"):
        asset = problem[key]
        if Path(asset).parts[:1] != ("VoxelFEM",):
            candidate = resolve_asset(asset, base_dir=source.parent)
            if not candidate.is_file():
                raise FileNotFoundError(
                    f"{key} for {source} was not found beside the problem file: {candidate}"
                )
            problem[key] = str(candidate)
    if config.grid is not None:
        problem["gridDimensions"] = list(config.grid)
    if config.volume is not None:
        problem["maxVolume"] = [config.volume]
    return problem


def load_problem(config):
    """Apply ENDR's historical fixed SIMP exponent."""
    problem = resolve_problem(config)
    problem["SIMPExponent"] = 3
    return problem
