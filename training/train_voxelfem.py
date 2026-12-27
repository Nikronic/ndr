"""Compatibility command for the native voxel topology optimizer."""

import argparse
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ndr import VoxelConfig, run_voxel
from ndr.cli import parse_adaptive_filtering, parse_grid


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jid", help="run identifier used for artifact folders")
    parser.add_argument("--grid", type=parse_grid, help='grid dimensions, for example "[90,30]"')
    parser.add_argument("--prob", type=Path, required=True, help="problem definition JSON")
    parser.add_argument("--v0", type=float, help="volume fraction")
    parser.add_argument("--mgl", type=int, default=2, help="multigrid levels, or 0 for direct FEM")
    parser.add_argument("--iter", type=int, default=5000, help="maximum optimizer iterations")
    parser.add_argument("--optim", choices=("OC", "LBFGS"), default="OC", help="native optimizer")
    parser.add_argument("--radius", type=int, default=1, help="voxel smoothing radius")
    parser.add_argument("--target-compliance", type=float, help="stop OC at this continuous compliance")
    parser.add_argument(
        "--af", type=parse_adaptive_filtering, default=(1, 1, 1, 1),
        help="four adaptive filter settings, or None to use the problem defaults",
    )
    args = parser.parse_args(argv)
    try:
        config = VoxelConfig(
            problem=args.prob, grid=args.grid, volume=args.v0, multigrid_levels=args.mgl,
            iterations=args.iter, optimizer=args.optim, radius=args.radius,
            adaptive_filtering=args.af, target_compliance=args.target_compliance, run_id=args.jid,
        )
    except ValueError as error:
        parser.error(str(error))
    run_voxel(config, os.environ.get("NDR_LOG_DIR", "logs"))


if __name__ == "__main__":
    main()
