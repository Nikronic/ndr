"""Read and write the legacy ENDR checkpoint format."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def read_checkpoint(path, *, map_location="cpu"):
    """Load a trusted local ENDR checkpoint on the requested device."""
    return torch.load(path, map_location=map_location)


def restore_model(model, checkpoint):
    """Restore parameters and the Fourier matrix stored outside state_dict."""
    model.load_state_dict(checkpoint["model_state_dict"])
    model.B = checkpoint["B"]
    model.scale = checkpoint["scale"]


def restore_checkpoint(path, model, *, optimizer=None, map_location="cpu"):
    """Restore weights and return the saved step when optimizer state is loaded."""
    checkpoint = read_checkpoint(path, map_location=map_location)
    restore_model(model, checkpoint)
    if optimizer is not None and "step" in checkpoint:
        optimizer.load_state_dict(checkpoint["optim_state_dict"])
        return checkpoint["step"]
    return None


def write_checkpoint(path, model, *, optimizer=None, step=None):
    """Write the legacy payload and replace the destination only after saving."""
    if step is not None and optimizer is None:
        raise ValueError("saving a training step requires the optimizer state")
    path = Path(path)
    checkpoint = {
        "scale": model.scale,
        "B": model.B,
        "model_state_dict": model.state_dict(),
    }
    if step is not None:
        checkpoint["step"] = step
        checkpoint["optim_state_dict"] = optimizer.state_dict()

    with TemporaryDirectory(dir=path.parent, prefix=".checkpoint-") as directory:
        pending = Path(directory) / path.name
        torch.save(checkpoint, str(pending))
        pending.replace(path)
