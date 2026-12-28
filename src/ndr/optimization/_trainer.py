"""Internal ENDR training and final evaluation."""

import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..io._artifacts import TrainingArtifacts
from ..io.checkpoints import restore_checkpoint
from ..fem.compliance import VoxelFEMFunction, compute_binary_compliance_loss
from ..problems import load_problem
from ..constraints import VolumeConstraint
from ..geometry import MeshGrid, coordinate_domain
from ..models import MLP
from ..models.initialization import init_homogeneous_
from ..fem.solver import compliance_problem, configure_threads


def run_training(config, output_dir):
    if config.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda requires a working CUDA-enabled PyTorch installation")
    configure_threads()
    with torch.autograd.set_detect_anomaly(False):
        return _TrainingRun(config, output_dir, torch.device(config.device)).run()


class _TrainingRun:
    """Hold the configuration and mutable state for one optimization."""

    def __init__(self, config, output_dir, device):
        self.config = config
        self.device = device
        self.log = sys.stderr.write if config.run_id is not None else print
        self.log(f"Experiment ID: {config.run_id}\n")
        self.started = time.perf_counter()
        self.problem = load_problem(config)
        self.grid = tuple(self.problem["gridDimensions"])
        self.artifacts = TrainingArtifacts(output_dir, config, self.problem)
        self.log(f"image path: {self.artifacts.images}/, loss path: {self.artifacts.loss}/\n")
        self.log(f"VoxelFEM problem configs: {self.problem}\n")

        torch.manual_seed(self.problem["seed"])
        np.random.seed(self.problem["seed"])
        target = torch.tensor(self.problem["maxVolume"]).to(device)
        self.policy = VolumeConstraint(config.volume_method, target, config.volume_cap)
        self.model = MLP(
            in_features=len(self.grid), n_neurons=config.width, n_layers=config.layers,
            embedding_size=config.embedding_size, scale=config.sigma, device="cpu",
            output_act=None if self.policy.hard else nn.Sigmoid(),
        ).to(device)
        target_volume = target.item()
        init_homogeneous_(self.model, target_volume)
        self.log(f"Homogenization has been applied on model with constant value: {target_volume}\n")
        self.log(f"Deep learning model config: {self.model}\n")
        self.history = []

    def _model_input(self):
        dataset = MeshGrid(self.grid, coordinate_domain(self.grid), flatten=False)
        # Preserve the legacy batch axis and the DataLoader's RNG consumption.
        batch = next(iter(DataLoader(dataset, batch_size=1, pin_memory=True, num_workers=0)))
        return batch.to(self.device)

    def _new_compliance_problem(self):
        return compliance_problem(
            self.problem, self.grid, self.policy.target.item(), self.config.multigrid_levels
        )

    def run(self):
        config = self.config
        optimizer = torch.optim.Adam(
            lr=config.learning_rate, params=self.model.parameters(), weight_decay=0.
        )
        start_step = 0
        if config.checkpoint is not None:
            start_step = restore_checkpoint(
                config.checkpoint, self.model, optimizer=optimizer, map_location=self.device
            ) or 0
        self.log(f"DL optim: {optimizer}, LR scheduler: None\n")

        self.model.train()
        inputs = self._model_input()
        simulator, problem_handle = self._new_compliance_problem()
        checkpoint_interval = max(1, config.iterations // config.checkpoint_count)

        def closure():
            optimizer.zero_grad()
            density = self.policy.physical_density(self.model(inputs).view(self.grid))
            objective = VoxelFEMFunction.apply(density.flatten().cpu(), problem_handle).to(self.device)
            value = objective.detach().item()
            loss = self.policy.training_loss(objective, density, self.log)
            loss.backward()
            self.history.append(value)
            self.log(
                f"Total Steps: {len(self.history)}, Resolution Steps: {step}, Compliance loss {value:.6f}, "
                f"Training loss {loss.detach().item():.6f}, Volume {density.detach().mean().item():.7f}\n"
            )
            return loss.detach().item()

        for step in tqdm(range(start_step, config.iterations), desc="Training: "):
            optimizer.step(closure)
            if (step + 1) % checkpoint_interval == 0:
                with torch.no_grad():
                    title = f"{self.artifacts.run_id}_iter{step}"
                    self.artifacts.save_checkpoint(self.model, title, step=step, optimizer=optimizer)
                    density = self.policy.physical_density(self.model(inputs))
                    self.artifacts.save_density(density, simulator, title, mesh_first=True)
                    if config.checkpoint_previews:
                        self.artifacts.save_checkpoint_preview(density, step + 1)

        grid_title = "x".join(map(str, self.grid))
        label = f"{config.run_id}_FF(HC{self.policy.hard}"
        details = f"_s{[config.sigma]}_{grid_title}"
        volume_label = f"{self.problem['problem_name']}_Vol{self.policy.target.detach().cpu().numpy()}"
        if self.history:
            with torch.no_grad():
                density = self.policy.physical_density(self.model(inputs))
                compute_binary_compliance_loss(density, VoxelFEMFunction.apply, problem_handle)
            self.artifacts.save_plot(
                self.history, f"{label}){details}_1x{len(self.history)}{volume_label}"
            )
        self.log(f"Overall runtime: {time.perf_counter() - self.started}\n")

        return self._evaluate(f"{label}_test){details}_{len(self.history)}{volume_label}")

    def _evaluate(self, title):
        inputs = self._model_input()
        simulator, problem_handle = self._new_compliance_problem()
        with torch.no_grad():
            self.model.eval()
            density = self.policy.physical_density(self.model(inputs))
            binary = compute_binary_compliance_loss(density, VoxelFEMFunction.apply, problem_handle)
            density = density.cpu()
            objective = VoxelFEMFunction.apply(density.flatten(), problem_handle)
        self.log(
            f"Final step, Compliance loss {objective.item():.6f}, "
            f"Binary Compliance loss {binary.item():.6f}, Volume {density.mean().item():.7f}\n"
        )
        result = self.artifacts.finish(
            self.model, density, simulator, title, self.history,
            compliance=objective.item(), binary_compliance=binary.item(),
        )
        if self.device.type == "cuda":
            self.log(
                f"CUDA peak allocated {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB, "
                f"peak reserved {torch.cuda.max_memory_reserved() / 2**20:.1f} MiB\n"
            )
        return result
