"""Orchestrate one ENDR run using the Python model, solver, and exporters."""

import sys
import time

from .artifacts import TrainingArtifacts, TrainingResult
from .config import ENDRConfig, load_problem
from .solver import compliance_problem, configure_threads


def train(config: ENDRConfig, output_dir) -> TrainingResult:
    """Train one design and save the density, checkpoint, and run metadata.

    Runs are serial because PyTorch RNG and native thread settings are shared.
    """
    import torch

    if config.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda requires a working CUDA-enabled PyTorch installation")
    configure_threads()
    with torch.autograd.set_detect_anomaly(False):
        return _train(config, output_dir, torch.device(config.device))


def _model_input(grid, device):
    from torch.utils.data import DataLoader

    from .geometry import MeshGrid, coordinate_domain

    dataset = MeshGrid(grid, coordinate_domain(grid), flatten=False)
    # Retain the legacy batch axis and the DataLoader's RNG consumption.
    batch = next(iter(DataLoader(dataset, batch_size=1, pin_memory=True, num_workers=0)))
    return batch.to(device)


def _train(config, output_dir, device):
    import matplotlib as mpl
    import numpy as np
    import torch
    from torch import nn
    from tqdm import tqdm

    mpl.use("Agg")

    import utils
    from .compliance import VoxelFEMFunction, compute_binary_compliance_loss
    from .constraints import VolumeConstraint
    from .models import MLP
    from .models.initialization import init_homogeneous_

    log = sys.stderr.write if config.run_id is not None else print
    log(f"Experiment ID: {config.run_id}\n")
    started = time.perf_counter()
    problem = load_problem(config)
    grid = tuple(problem["gridDimensions"])
    artifacts = TrainingArtifacts(output_dir, config.run_id)
    log(f"image path: {artifacts.images}, loss path: {artifacts.loss}\n")
    log(f"VoxelFEM problem configs: {problem}\n")

    torch.manual_seed(problem["seed"])
    np.random.seed(problem["seed"])
    target = torch.tensor(problem["maxVolume"]).to(device)
    policy = VolumeConstraint(config.volume_method, target, config.volume_cap)
    model = MLP(
        in_features=len(grid), n_neurons=config.width, n_layers=config.layers,
        embedding_size=config.embedding_size, scale=config.sigma, device="cpu",
        output_act=None if policy.hard else nn.Sigmoid(),
    ).to(device)
    target_volume = target.item()
    init_homogeneous_(model, target_volume)
    log(f"Homogenization has been applied on model with constant value: {target_volume}\n")
    log(f"Deep learning model config: {model}\n")
    optimizer = torch.optim.Adam(lr=config.learning_rate, params=model.parameters(), weight_decay=0.)
    start_step = 0
    if config.checkpoint is not None:
        start_step = utils.load_weights(model, optimizer, config.checkpoint, map_location=device) or 0
    log(f"DL optim: {optimizer}, LR scheduler: None\n")

    model.train()
    inputs = _model_input(grid, device)
    simulator, problem_handle = compliance_problem(problem, grid, target.item(), config.multigrid_levels)
    compliance = VoxelFEMFunction.apply
    history = []
    checkpoint_interval = max(1, config.iterations // config.checkpoint_count)

    def closure():
        optimizer.zero_grad()
        density = policy.physical_density(model(inputs).view(grid))
        objective = compliance(density.flatten().cpu(), problem_handle).to(device)
        value = objective.detach().item()
        loss = policy.training_loss(objective, density, log)
        loss.backward()
        history.append(value)
        log(
            f"Total Steps: {len(history)}, Resolution Steps: {step}, Compliance loss {value:.6f}, "
            f"Training loss {loss.detach().item():.6f}, Volume {density.detach().mean().item():.7f}\n"
        )
        return loss.detach().item()

    for step in tqdm(range(start_step, config.iterations), desc="Training: "):
        optimizer.step(closure)
        if (step + 1) % checkpoint_interval == 0:
            with torch.no_grad():
                title = f"{artifacts.run_id}_iter{step}"
                artifacts.save_checkpoint(model, title, step=step, optim=optimizer)
                density = policy.physical_density(model(inputs))
                artifacts.save_density(density, simulator, grid, title, mesh_first=True)

    grid_title = "x".join(map(str, grid))
    label = f"{config.run_id}_FF(HC{policy.hard}"
    details = f"_s{[config.sigma]}_{grid_title}"
    volume_label = f"{problem['problem_name']}_Vol{target.detach().cpu().numpy()}"
    if history:
        with torch.no_grad():
            density = policy.physical_density(model(inputs))
            compute_binary_compliance_loss(density, compliance, problem_handle)
        artifacts.save_plot(
            history, f"{label}){details}_1x{len(history)}{volume_label}"
        )
    log(f"Overall runtime: {time.perf_counter() - started}\n")

    return _evaluate(
        config, problem, model, artifacts, grid, policy, compliance, history,
        f"{label}_test){details}_{len(history)}{volume_label}", device, log,
    )


def _evaluate(config, problem, model, artifacts, grid, policy, compliance, history,
              title, device, log):
    import torch
    from .compliance import compute_binary_compliance_loss

    inputs = _model_input(grid, device)
    simulator, problem_handle = compliance_problem(
        problem, grid, policy.target.item(), config.multigrid_levels
    )
    with torch.no_grad():
        model.eval()
        density = policy.physical_density(model(inputs))
        binary = compute_binary_compliance_loss(density, compliance, problem_handle)
        density = density.cpu()
        objective = compliance(density.flatten(), problem_handle)
    log(
        f"Final step, Compliance loss {objective.item():.6f}, "
        f"Binary Compliance loss {binary.item():.6f}, Volume {density.mean().item():.7f}\n"
    )
    result = artifacts.finish(
        config, problem, model, density, simulator, grid, title, [*history, objective.item()],
        objective.item(), binary.item(), len(history),
    )
    if device.type == "cuda":
        log(
            f"CUDA peak allocated {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB, "
            f"peak reserved {torch.cuda.max_memory_reserved() / 2**20:.1f} MiB\n"
        )
    return result
