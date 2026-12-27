"""Argument parsing shared by the legacy commands."""

import argparse
import ast


def parse_grid(text):
    try:
        grid = ast.literal_eval(text)
    except (ValueError, SyntaxError) as error:
        raise argparse.ArgumentTypeError("expected a list of grid dimensions") from error
    if grid is None:
        return None
    if not isinstance(grid, (list, tuple)) or not all(type(size) is int for size in grid):
        raise argparse.ArgumentTypeError("expected a list of integer grid dimensions")
    return tuple(grid)


def parse_adaptive_filtering(text):
    try:
        values = ast.literal_eval(text)
    except (ValueError, SyntaxError) as error:
        raise argparse.ArgumentTypeError("expected four adaptive filter settings or None") from error
    if values is None:
        return None
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        raise argparse.ArgumentTypeError("expected four adaptive filter settings or None")
    return tuple(values)
