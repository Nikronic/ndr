"""Artifact output for ENDR, retaining the legacy file layout."""

from dataclasses import asdict
import json
import os
from pathlib import Path

import numpy as np

import multires_utils
import utils
import visualizations

from .results import TrainingResult


class TrainingArtifacts:
    """Keep filename conventions and exporters outside the optimizer loop."""

    def __init__(self, output_dir, run_id):
        self.root = Path(output_dir)
        folders = [self.root / name / "ff" for name in ("images", "loss", "densities", "weights")]
        for folder in folders:
            folder.mkdir(parents=True, exist_ok=True)
        suffix = multires_utils.mkdir_multires_exp(
            *(str(folder) + "/" for folder in folders), experiment_id=run_id
        )
        self.run_id = suffix.rstrip("/")
        self.images, self.loss, self.densities, self.weights = [
            str(folder / self.run_id) + "/" for folder in folders
        ]

    def save_density(self, density, simulator, grid, title, *, mesh_first=False):
        value = density if len(grid) == 2 else simulator
        if mesh_first:
            utils.save_for_interactive_vis(density, grid, title, True, path=self.images)
        utils.save_densities(value, grid, title, True, True, path=self.densities)
        if not mesh_first:
            utils.save_for_interactive_vis(density, grid, title, True, path=self.images)

    def save_checkpoint(self, model, title, **kwargs):
        utils.save_weights(model, title, True, path=self.weights, **kwargs)

    def save_plot(self, history, title):
        maximum = np.max(history)
        visualizations.loss_vis(
            history, title, True, path=self.loss, ylim=maximum if maximum < 1000 else 1000
        )

    def finish(self, config, problem, model, density, simulator, grid, title, history,
               compliance, binary_compliance, steps):
        self.save_density(density, simulator, grid, title)
        self.save_plot(history, title.replace("test", "overall"))
        self.save_checkpoint(model, self.run_id)
        checkpoint = Path(self.weights) / (self.run_id + ".pt")
        suffix = "_pred.npy" if len(grid) == 2 else "_pred.mesh"
        field = Path(self.densities) / (title + suffix)
        manifest = Path(self.weights) / "result.json"
        preview = None
        if len(grid) == 2:
            visualizations.density_vis(
                density, compliance, grid, title, binary_loss=binary_compliance, path=self.images
            )
            preview = Path(self.images) / (title + ".png")
        result = TrainingResult(
            compliance, binary_compliance, density.mean().item(),
            steps, problem["seed"], grid, checkpoint, field, manifest, preview,
        )
        settings = asdict(config)
        settings["checkpoint"] = str(config.checkpoint) if config.checkpoint is not None else None
        settings["problem"] = str(config.problem)
        payload = asdict(result)
        for key in ("checkpoint", "density", "manifest", "preview"):
            if payload[key] is not None:
                payload[key] = os.path.relpath(payload[key], manifest.parent)
        payload["settings"] = settings
        payload["problem"] = problem
        manifest.write_text(json.dumps(payload, indent=2) + "\n")
        return result
