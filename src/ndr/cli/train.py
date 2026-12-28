"""Command-line settings for ENDR training."""

import os
from pathlib import Path

from ..optimization import ENDRConfig, train
from ._arguments import parse_grid


def configure_parser(parser):
    parser.add_argument('--jid', help='Slurm job id to name experiment dirs with it')
    parser.add_argument('--grid', type=parse_grid, help='grid dimension in a list of int e.g. "[40, 20, 10]"')
    parser.add_argument('--prob', type=Path, required=True, help='problem BCs and other arguments in a JSON file')
    parser.add_argument('--v0', type=float, help='Volume constraint as a float')
    parser.add_argument('--mgl', type=int, help='Multigrid levels. Use 0 for direct Cholesky. Grid axes must be divisible by 2**levels.', default=2)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')

    # ENDR settings
    parser.add_argument('--vcs', help='volume constraint satisfier', default='maxed_barrier')
    parser.add_argument('--checkpoint', type=Path, help='path to previous pytorch checkpoint (e.g. "logs/weights/ff/4932098/4932098_iter2996.pt"). In case of "None", training will be started all over again.')
    parser.add_argument('--es', type=int, help='Fourier features size (embedding size)', default=1024)
    parser.add_argument('--nn', type=int, help='number of neurons (width size)', default=512)
    parser.add_argument('--nl', type=int, help='number of hidden layers (depth size)', default=4)
    parser.add_argument('--lr', type=float, help='learning rate of Adam optim', default=3e-4)
    parser.add_argument('--iter', type=int, help='maximum number of iteration as a explicit stopping criterion', default=5000)
    parser.add_argument('--cs', type=int, help='checkpoint size (an instance will be saved by iter/cs)', default=100)
    parser.add_argument("--checkpoint-previews", action="store_true", help="save a PNG at each 2D checkpoint")
    parser.add_argument('--sigma', type=float, required=True, help='Scale (sigma) of the Fourier features Gaussian distribution')
    parser.add_argument('--volume-cap', default='1500',
                        help='Soft volume penalty weight cap, or "paper" for the first-step estimate')
    parser.add_argument("--output", type=Path, help="directory for run artifacts")
    parser.set_defaults(handler=run, command_parser=parser)


def run(args, parser):
    try:
        cap = None if args.volume_cap == "paper" else float(args.volume_cap)
        config = ENDRConfig(
            problem=args.prob, sigma=args.sigma, grid=args.grid, volume=args.v0,
            multigrid_levels=args.mgl, device=args.device, volume_method=args.vcs,
            checkpoint=args.checkpoint, embedding_size=args.es, width=args.nn,
            layers=args.nl, learning_rate=args.lr, iterations=args.iter,
            checkpoint_count=args.cs, volume_cap=cap, run_id=args.jid,
            checkpoint_previews=args.checkpoint_previews,
        )
    except ValueError as error:
        parser.error(str(error))

    train(config, args.output or os.environ.get("NDR_LOG_DIR", "logs"))
