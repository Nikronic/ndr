"""Public ENDR training entry point."""

from .config import ENDRConfig
from ..io.results import TrainingResult


def train(config: ENDRConfig, output_dir) -> TrainingResult:
    """Train one design and save the density, checkpoint, and run metadata.

    Runs are serial because PyTorch RNG and native thread settings are shared.
    """
    from ._trainer import run_training

    return run_training(config, output_dir)
