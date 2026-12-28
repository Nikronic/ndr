"""Command-line entry points for design experiments."""

import argparse
from dataclasses import replace
from pathlib import Path

from ..optimization.config import mbb_paper, mbb_quick
from ..optimization.experiments import sweep
from .train import configure_parser as configure_train_parser
from .voxel import configure_parser as configure_voxel_parser


def check_runtime(device):
    """Check that the selected Python environment can load the solver."""
    import torch

    from ..fem.solver import configure_threads

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment")
    configure_threads()
    import pyVoxelFEM

    return torch.__version__, pyVoxelFEM.__file__


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("check", help="check the Python, device, and native bindings")
    check.add_argument("--device", choices=("cpu", "cuda"), default="cpu")

    experiment = commands.add_parser("sweep", help="train MBB designs at one or more scales")
    experiment.add_argument("output", type=Path, help="new directory for the sweep")
    experiment.add_argument(
        "--preset", choices=("smoke", "paper"), default="smoke",
        help="smoke uses 90 × 30 for 10 steps; paper uses 300 × 100 for 5,000 steps",
    )
    experiment.add_argument("--sigma", type=float, nargs="+", help="override the preset scales")
    experiment.add_argument("--grid", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    experiment.add_argument("--steps", type=int, help="override the preset training budget")
    experiment.add_argument("--device", choices=("cpu", "cuda"), help="override the preset device")

    configure_train_parser(commands.add_parser("train", help="train one ENDR design"))
    configure_voxel_parser(commands.add_parser("voxel", help="run native voxel optimization"))

    args = parser.parse_args(argv)
    if hasattr(args, "handler"):
        return args.handler(args, args.command_parser)
    if args.command == "check":
        try:
            version, bindings = check_runtime(args.device)
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            check.exit(1, f"NDR environment check failed: {error}\n")
        print(f"PyTorch {version} · device {args.device} · VoxelFEM {bindings}")
        return

    if args.preset == "paper":
        config, default_sigmas = mbb_paper(), tuple(range(2, 14))
    else:
        config, default_sigmas = mbb_quick(), (2,)
    try:
        config = replace(
            config,
            grid=tuple(args.grid) if args.grid is not None else config.grid,
            iterations=args.steps if args.steps is not None else config.iterations,
            device=args.device or config.device,
        )
        results = sweep(config, args.sigma or default_sigmas, args.output)
    except (FileExistsError, ValueError) as error:
        experiment.exit(1, f"NDR sweep failed: {error}\n")
    print(f"Saved {len(results)} cases to {args.output / 'summary.csv'}")
