"""Artifact output for 2D and 3D experiments in the legacy layout."""

import os
from pathlib import Path
import sys

import numpy as np

from . import fields, plots
from ._directories import mkdir_multires_exp

from .results import TrainingResult, VoxelResult, write_result
from .checkpoints import write_checkpoint


def _legacy_directory(path):
    """Adapt a Path to the older exporters that concatenate filenames."""
    return str(path) + os.sep


class RunArtifacts:
    """Share run folders, previews, and result metadata across optimizers."""

    def __init__(self, output_dir, config, problem, family):
        self.root = Path(output_dir)
        self.config = config
        self.problem = problem
        self.grid = tuple(problem["gridDimensions"])
        names = ("images", "loss", "densities", "weights") if family == "ff" else (
            "images", "loss", "densities"
        )
        folders = [self.root / name / family for name in names]
        for folder in folders:
            folder.mkdir(parents=True, exist_ok=True)
        suffix = mkdir_multires_exp(
            *map(_legacy_directory, folders), experiment_id=config.run_id
        )
        self.run_id = suffix.rstrip("/")
        paths = [folder / self.run_id for folder in folders]
        self.images, self.loss, self.densities = paths[:3]
        self.weights = paths[3] if family == "ff" else None

    def save_plot(self, history, title):
        if not len(history):
            return
        maximum = np.max(history)
        plots.loss_vis(
            history, title, True, path=_legacy_directory(self.loss),
            ylim=maximum if maximum < 1000 else 1000,
        )

    def save_preview(self, density, title, compliance, binary, *, prediction):
        if len(self.grid) != 2:
            return None
        plots.density_vis(
            density, compliance, self.grid, title, prediction=prediction, binary_loss=binary,
            path=_legacy_directory(self.images),
        )
        return self.images / (title + (".png" if prediction else "_gt.png"))


class TrainingArtifacts(RunArtifacts):
    """Write neural checkpoints and predictions."""

    def __init__(self, output_dir, config, problem):
        super().__init__(output_dir, config, problem, "ff")

    def save_checkpoint_preview(self, density, completed_steps):
        if len(self.grid) == 2:
            path = self.images / f"progress-step-{completed_steps:06d}.png"
            field = density.detach().cpu().numpy().reshape(self.grid).T
            plots.save_density_image(field, path)

    def save_density(self, density, simulator, title, *, mesh_first=False):
        value = density if len(self.grid) == 2 else simulator
        images = _legacy_directory(self.images)
        if mesh_first:
            fields.save_for_interactive_vis(density, self.grid, title, True, path=images)
        fields.save_densities(
            value, self.grid, title, True, True, path=_legacy_directory(self.densities)
        )
        if not mesh_first:
            fields.save_for_interactive_vis(density, self.grid, title, True, path=images)

    def save_checkpoint(self, model, title, *, optimizer=None, step=None):
        path = self.weights / (title + ".pt")
        write_checkpoint(path, model, optimizer=optimizer, step=step)
        if step is not None:
            sys.stderr.write(f"Checkpoint saved at step {step}.\n")
        return path

    def finish(self, model, density, simulator, title, history, *, compliance, binary_compliance):
        self.save_density(density, simulator, title)
        self.save_plot([*history, compliance], title.replace("test", "overall"))
        checkpoint = self.save_checkpoint(model, self.run_id)
        suffix = "_pred.npy" if len(self.grid) == 2 else "_pred.mesh"
        field = self.densities / (title + suffix)
        manifest = self.weights / "result.json"
        preview = self.save_preview(density, title, compliance, binary_compliance, prediction=True)
        result = TrainingResult(
            compliance, binary_compliance, density.mean().item(),
            len(history), self.problem["seed"], self.grid, checkpoint, field, manifest, preview,
        )
        write_result(result, self.config, self.problem)
        return result


class VoxelArtifacts(RunArtifacts):
    """Write filtered voxel fields using the legacy ground-truth filenames."""

    def __init__(self, output_dir, config, problem):
        super().__init__(output_dir, config, problem, "gt")

    def save_density(self, simulator, title):
        fields.save_for_interactive_vis(
            simulator, self.grid, title, True, path=_legacy_directory(self.images)
        )
        field = simulator.getDensities() if len(self.grid) == 2 else simulator
        fields.save_densities(
            field, self.grid, title, True, False, path=_legacy_directory(self.densities)
        )
        return self.densities / (title + ("_gt.npy" if len(self.grid) == 2 else "_gt.mesh"))

    def finish(self, solution, density, title):
        field = self.save_density(solution.simulator, title)
        self.save_plot(solution.history, title)
        preview = self.save_preview(
            density, title, solution.compliance, solution.binary_compliance, prediction=False
        )
        result = VoxelResult(
            solution.compliance, solution.binary_compliance, float(density.mean()),
            solution.steps, self.problem["seed"], self.grid,
            field, self.densities / "result.json", preview,
        )
        write_result(result, self.config, self.problem)
        return result
