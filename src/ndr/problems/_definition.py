"""Load problem data and apply per-run overrides."""

import json

from ._assets import problem_path


def resolve_problem(config):
    """Load a problem JSON and apply run-level mesh and volume overrides."""
    problem = json.loads(problem_path(config.problem).read_text())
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
