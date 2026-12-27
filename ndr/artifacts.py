"""Artifact output for ENDR, retaining the legacy file layout."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

import numpy as np

import multires_utils
import utils
import visualizations

from .results import TrainingResult
from .checkpoints import write_checkpoint


def _legacy_directory(path):
    """Adapt a Path to the older exporters that concatenate filenames."""
    return str(path) + os.sep


class TrainingArtifacts:
    """Keep filename conventions and exporters outside the optimizer loop."""

    def __init__(self, output_dir, config, problem):
        self.root = Path(output_dir)
        self.config = config
        self.problem = problem
        self.grid = tuple(problem["gridDimensions"])
        folders = [self.root / name / "ff" for name in ("images", "loss", "densities", "weights")]
        for folder in folders:
            folder.mkdir(parents=True, exist_ok=True)
        suffix = multires_utils.mkdir_multires_exp(
            *map(_legacy_directory, folders), experiment_id=config.run_id
        )
        self.run_id = suffix.rstrip("/")
        self.images, self.loss, self.densities, self.weights = [
            folder / self.run_id for folder in folders
        ]

    def save_density(self, density, simulator, title, *, mesh_first=False):
        value = density if len(self.grid) == 2 else simulator
        images = _legacy_directory(self.images)
        if mesh_first:
            utils.save_for_interactive_vis(density, self.grid, title, True, path=images)
        utils.save_densities(
            value, self.grid, title, True, True, path=_legacy_directory(self.densities)
        )
        if not mesh_first:
            utils.save_for_interactive_vis(density, self.grid, title, True, path=images)

    def save_checkpoint(self, model, title, *, optimizer=None, step=None):
        path = self.weights / (title + ".pt")
        write_checkpoint(path, model, optimizer=optimizer, step=step)
        if step is not None:
            sys.stderr.write(f"Checkpoint saved at step {step}.\n")
        return path

    def save_plot(self, history, title):
        maximum = np.max(history)
        visualizations.loss_vis(
            history, title, True, path=_legacy_directory(self.loss),
            ylim=maximum if maximum < 1000 else 1000,
        )

    def finish(self, model, density, simulator, title, history, *, compliance, binary_compliance):
        self.save_density(density, simulator, title)
        self.save_plot([*history, compliance], title.replace("test", "overall"))
        checkpoint = self.save_checkpoint(model, self.run_id)
        suffix = "_pred.npy" if len(self.grid) == 2 else "_pred.mesh"
        field = self.densities / (title + suffix)
        manifest = self.weights / "result.json"
        preview = None
        if len(self.grid) == 2:
            visualizations.density_vis(
                density, compliance, self.grid, title, binary_loss=binary_compliance,
                path=_legacy_directory(self.images),
            )
            preview = self.images / (title + ".png")
        result = TrainingResult(
            compliance, binary_compliance, density.mean().item(),
            len(history), self.problem["seed"], self.grid, checkpoint, field, manifest, preview,
        )
        settings = asdict(self.config)
        settings["checkpoint"] = str(self.config.checkpoint) if self.config.checkpoint is not None else None
        settings["problem"] = str(self.config.problem)
        payload = asdict(result)
        for key in ("checkpoint", "density", "manifest", "preview"):
            if payload[key] is not None:
                payload[key] = os.path.relpath(payload[key], manifest.parent)
        payload["settings"] = settings
        payload["problem"] = self.problem
        manifest.write_text(json.dumps(payload, indent=2) + "\n")
        return result
