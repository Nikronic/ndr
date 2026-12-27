"""Configuration and orchestration for the existing ENDR training procedure."""

from contextlib import contextmanager
from dataclasses import dataclass
import copy
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Optional, Tuple


@dataclass(frozen=True)
class ENDRConfig:
    problem: Path
    sigma: float
    grid: Optional[Tuple[int, ...]] = None
    volume: Optional[float] = None
    multigrid_levels: int = 2
    device: str = "cpu"
    volume_method: str = "maxed_barrier"
    checkpoint: Optional[Path] = None
    embedding_size: int = 1024
    width: int = 512
    layers: int = 4
    learning_rate: float = 3e-4
    iterations: int = 5000
    checkpoint_count: int = 100
    volume_cap: Optional[float] = 1500
    run_id: Optional[str] = None

    def __post_init__(self):
        if self.device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        if self.grid is not None and (
            len(self.grid) not in (2, 3)
            or any(type(size) is not int or size < 1 for size in self.grid)
        ):
            raise ValueError("grid must have two or three positive dimensions")
        if not math.isfinite(self.sigma) or self.sigma < 0:
            raise ValueError("sigma must be finite and nonnegative")
        if self.iterations <= 0 or self.checkpoint_count <= 0:
            raise ValueError("iterations and checkpoint count must be positive")
        if self.volume_cap is None and self.volume_method != "maxed_barrier":
            raise ValueError("--volume-cap paper requires --vcs maxed_barrier")


@dataclass(frozen=True)
class TrainingResult:
    compliance: float
    binary_compliance: float
    volume: float
    steps: int


@contextmanager
def _legacy_device(torch, device):
    # The legacy model, volume solver and checkpoint reader consult this flag.
    # Limit the override to one training run until those callers take a device.
    cuda_available = torch.cuda.is_available
    if device == "cuda" and not cuda_available():
        raise ValueError("--device cuda requires a working CUDA-enabled PyTorch installation")
    if device == "cpu":
        torch.cuda.is_available = lambda: False
    try:
        yield
    finally:
        torch.cuda.is_available = cuda_available


def train(config: ENDRConfig, output_dir) -> TrainingResult:
    """Train one design and write the legacy artifacts under output_dir.

    The legacy device selector and native thread settings require serial runs.
    """
    import torch

    with _legacy_device(torch, config.device), torch.autograd.set_detect_anomaly(False):
        return _train(config, output_dir)


def _train(config, output_dir):
    import matplotlib as mpl
    import numpy as np
    import psutil
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    mpl.use("Agg")
    native_directory = Path(__file__).resolve().parents[1] / "VoxelFEM" / "python"
    for directory in (native_directory, native_directory / "helpers"):
        if str(directory) not in sys.path:
            sys.path.append(str(directory))

    import pyVoxelFEM
    import parallelism
    from ipopt_helpers import initializeTensorProductSimulator

    import fem
    from fem import VoxelFEMFunction
    import filtering
    import multires_utils
    from networks import MLP
    import utils
    from utils import MeshGrid
    import visualizations

    experiment_id = config.run_id
    log = sys.stderr.write if experiment_id is not None else print
    log("Experiment ID: {}\n".format(experiment_id))

    # PyTorch related global variables
    fem_threads = int(os.environ.get('MESHFEM_NUM_THREADS', psutil.cpu_count(logical=False)))
    parallelism.set_max_num_tbb_threads(fem_threads)
    parallelism.set_gradient_assembly_num_threads(min(fem_threads, 8))

    # global variables that control visualizing/saving problem domain, losses, etc.
    visualize = True
    save_model = True
    save_density = True

    # record runtime
    start_time = time.perf_counter()
    # cantilever_flexion
    problem_path = config.problem
    checkpoint_path = config.checkpoint
    gridDimensions = list(config.grid) if config.grid is not None else None
    max_resolution = None  # TODO

    # multires hyperparameters
    volume_constraint_satisfier = config.volume_method
    # using filtering as post processing after each iteration (e.g. does not affect if combined with constraint satisfaction)
    ## (0<...<1, _, True|False) means (no update, _, usage) filters respectively
    adaptive_filtering_configs = {}
    adaptive_filtering_configs['projection_filter'] = False
    adaptive_filtering_configs['beta_init'] = 1
    adaptive_filtering_configs['beta_interval'] = 0.1
    adaptive_filtering_configs['beta_scaler'] = -1
    adaptive_filtering_configs['smoothing_filter'] = False
    adaptive_filtering_configs['radius_init'] = 1
    adaptive_filtering_configs['radius_interval'] = 0.1
    adaptive_filtering_configs['radius_scaler'] = -1
    adaptive_filtering_configs['gaussian_filter'] = False
    adaptive_filtering_configs['sigma_init'] = 1
    adaptive_filtering_configs['sigma_interval'] = 0.1
    adaptive_filtering_configs['sigma_scaler'] = -1

    is_volume_constraint_satisfier_hard = fem.type_of_volume_constaint_satisfier(mode=volume_constraint_satisfier)
    embedding_size = config.embedding_size
    n_neurons = config.width
    n_layers  = config.layers
    multigrid_levels = config.multigrid_levels
    learning_rate = config.learning_rate
    maxVolume = config.volume
    checkpoint_size = config.checkpoint_count
    weight_decay = 0.0
    use_scheduler = None
    epoch_mode = 'constant'

    # hyper parameter of positional encoding in NeRF
    scale = [config.sigma]  # TODO
    use_multigrid = multigrid_levels > 0
    volume_cap = config.volume_cap
    SIMPExponent = 3
    resolutions = multires_utils.prepare_resolutions(interval=0, start=0, end=1, order='ftc', repeat_res=1)[:-1]
    epoch_sizes = multires_utils.prepare_epoch_sizes(n_resolutions=len(resolutions),
                                                     start=800, end=1500,
                                                     mode=epoch_mode, constant_value=config.iterations)
    mrconfprint = 'epoch mode: {}, '.format(epoch_mode)
    mrconfprint += 'adaptive filtering configs: {} \n'.format(adaptive_filtering_configs)
    mrconfprint += 'Volume constraint satisfier: {} (hard: {})\n'.format(volume_constraint_satisfier,
                                                                         is_volume_constraint_satisfier_hard)
    log(mrconfprint)
    log('scale: {}, fourier embedding size: {}\n'.format(scale, embedding_size))
    log('Multigrid solver coarse levels: {}\n'.format(multigrid_levels))

    # create experiments folders for each run
    log_base_path = str(output_dir).rstrip('/') + '/'
    log_image_path = '{}images/ff/'.format(log_base_path)
    log_loss_path =  '{}loss/ff/'.format(log_base_path)
    log_weights_path = '{}weights/ff/'.format(log_base_path)
    log_densities_path = '{}densities/ff/'.format(log_base_path)
    for path in (log_image_path, log_loss_path, log_weights_path, log_densities_path):
        Path(path).mkdir(parents=True, exist_ok=True)
    append_path = multires_utils.mkdir_multires_exp(log_image_path, log_loss_path, log_densities_path,
                                                    log_weights_path, None, experiment_id=experiment_id)
    log_image_path = '{}images/ff/{}'.format(log_base_path, append_path)
    log_loss_path =  '{}loss/ff/{}'.format(log_base_path, append_path)
    log_weights_path =  '{}weights/ff/{}'.format(log_base_path, append_path)
    log_densities_path = '{}densities/ff/{}'.format(log_base_path, append_path)
    log('image path: {}, loss path: {}\n'.format(log_image_path, log_loss_path))


    with open(problem_path, 'r') as j:
         configs = json.loads(j.read())

    # hyperparameters of the problem
    problem_name = configs['problem_name']
    MATERIAL_PATH = configs['MATERIAL_PATH']
    BC_PATH = configs['BC_PATH']
    orderFEM = configs['orderFEM']
    domainCorners = configs['domainCorners']
    if gridDimensions is None:
        gridDimensions = configs['gridDimensions']
    else:
        configs['gridDimensions'] = gridDimensions
    E0 = configs['E0']
    Emin = configs['Emin']
    if SIMPExponent is None:
        SIMPExponent = configs['SIMPExponent']
    else:
        configs['SIMPExponent'] = SIMPExponent
    if maxVolume is None:
        maxVolume = torch.tensor(configs['maxVolume'])
    else:
        configs['maxVolume'] = [maxVolume]
        maxVolume = torch.tensor(configs['maxVolume'])
    if adaptive_filtering_configs is None:
        adaptive_filtering_configs = configs['adaptive_filtering']
    seed = configs['seed']
    log('VoxelFEM problem configs: {}\n'.format(configs))

    gridDimensions_ = copy.deepcopy(gridDimensions)
    if max_resolution is None:
        max_resolution = gridDimensions

    # reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        maxVolume = maxVolume.cuda()

    dimension = len(gridDimensions)
    domain = np.tile([0., 1.], (dimension, 1))
    log('Domain: {}\n'.format(domain))

    # deep learning modules
    if is_volume_constraint_satisfier_hard:
        nerf_model = MLP(in_features=dimension, out_features=1, n_neurons=n_neurons, n_layers=n_layers, embedding_size=embedding_size,
                         scale=scale[0], hidden_act=nn.ReLU(), output_act=None)
    else:
        nerf_model = MLP(in_features=dimension, out_features=1, n_neurons=n_neurons, n_layers=n_layers, embedding_size=embedding_size,
                         scale=scale[0], hidden_act=nn.ReLU(), output_act=nn.Sigmoid())
    model = nerf_model
    if torch.cuda.is_available():
        model.cuda()

    # apply homogenization
    fem.homogeneous_init(model=model, constant=maxVolume.item())
    log('Deep learning model config: {}\n'.format(model))

    # filtering
    projection_filter = filtering.ProjectionFilter(beta=adaptive_filtering_configs['beta_init'], normalized=True)
    smoothing_filter = filtering.SmoothingFilter(radius=adaptive_filtering_configs['radius_init'])
    gauss_smoothing_filter = filtering.GaussianSmoothingFilter(sigma=adaptive_filtering_configs['sigma_init'])
    filters = [projection_filter, smoothing_filter, gauss_smoothing_filter]

    # optim
    optim = torch.optim.Adam(lr=learning_rate, params=model.parameters(), weight_decay=weight_decay)

    # loading checkpoint if any path has been provided
    init_step = 0
    if checkpoint_path is not None:
        init_step = utils.load_weights(model, optim, checkpoint_path)

    # reduce on plateau
    scheduler = None
    if use_scheduler == 'reduce_on_plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=optim, mode='min', patience=10)
    if use_scheduler == 'multi_step_lr':
        milestones_step = 100
        milestones = [i*milestones_step for i in range(1, 4)]
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=optim, milestones=milestones, gamma=0.3)
    log('DL optim: {}, LR scheduler: {}\n'.format(optim, scheduler))
    log('L2 Regularization: {}\n'.format(weight_decay))

    # training
    actual_steps = 0  # overall number of iterations over all resolutions
    compliance_loss_array = []

    for idx, res in enumerate(resolutions):

        model.train()

        gridDimensions = tuple(np.array(gridDimensions_) + res * np.array(domainCorners[1]))
        log('New resolution within multires loop: {}\n'.format(gridDimensions))

        if torch.cuda.is_available():
            maxVolume = maxVolume.cuda()

        # deep learning modules
        sample_domain = utils.cell_center_domain(gridDimensions) if dimension == 2 else domain
        dataset = MeshGrid(sidelen=gridDimensions, domain=sample_domain, flatten=False)
        dataloader = DataLoader(dataset, batch_size=1, pin_memory=True, num_workers=0)
        model_input = next(iter(dataloader))

        # we dont want to update input in nerf so dont enable grads here
        if torch.cuda.is_available():
            model_input = model_input.cuda()

        # topopt (via VoxelFEM-Optimization-Problem)
        constraints = [pyVoxelFEM.TotalVolumeConstraint(maxVolume.item())]
        uniformDensity = maxVolume.item()
        tps = initializeTensorProductSimulator(
            orderFEM, domainCorners, gridDimensions, uniformDensity, E0, Emin, SIMPExponent, MATERIAL_PATH, BC_PATH)
        if use_multigrid:
            objective = pyVoxelFEM.MultigridComplianceObjective(tps.multigridSolver(multigrid_levels))
            objective.tol = 1e-4  # TODO
            objective.mgIterations = 1  # TODO
            objective.fullMultigrid = True
            objective.zeroInit = False  # TODO
            objective.mgSmoothingIterations = 2  # TODO
        else:
            objective = pyVoxelFEM.ComplianceObjective(tps)
        top = pyVoxelFEM.TopologyOptimizationProblem(tps, objective, constraints, [])

        # instantiate autograd.Function for VoxelFEM engine
        voxelfem_engine = VoxelFEMFunction.apply

        # reset adaptive filtering
        filtering.reset_adaptive_filtering(filters=filters, configs=adaptive_filtering_configs)

        # save loss values for plotting
        compliance_loss_array_res = []

        ckp_step = max(1, epoch_sizes[idx] // checkpoint_size)
        # training of xPhys
        for step in tqdm(range(init_step, epoch_sizes[idx]), desc='Training: '):

            def closure():
                optim.zero_grad()

                # aka x
                density = model(model_input)
                density = density.view(gridDimensions)

                # aka xPhys
                if is_volume_constraint_satisfier_hard:
                    density = fem.satisfy_volume_constraint(density=density, max_volume=maxVolume, compliance_loss=None,
                                                            mode=volume_constraint_satisfier, projection=projection_filter)
                else:
                    density = torch.clamp(density, min=0., max=1.)

                # adaptive filtering
                if adaptive_filtering_configs is not None:
                    density = filtering.apply_filters_group(x=density, filters=filters, configs=adaptive_filtering_configs)
                    filtering.update_adaptive_filtering(iteration=step, filters=filters, configs=adaptive_filtering_configs)

                # compliance for predicted xPhys
                compliance_loss = voxelfem_engine(density.flatten().cpu(), top).to(density.device)
                continuous_compliance = compliance_loss.detach().item()

                nonlocal actual_steps, volume_cap
                actual_steps += 1

                # for 'soft' volume constraint
                # TODO: #62 make it adaptive, first use small values then after 100, 200 iterations, use the larger recommended value
                if not is_volume_constraint_satisfier_hard:
                    if volume_cap is None:
                        initial_volume_loss = -torch.log1p(maxVolume - density.detach().mean()).item()
                        if initial_volume_loss <= 0:
                            raise ValueError('The paper volume cap requires a positive initial volume loss')
                        volume_cap = continuous_compliance / (3.0 * initial_volume_loss)
                        log('Initial volume penalty cap: {:.6f}\n'.format(volume_cap))
                    volume_loss = fem.satisfy_volume_constraint(density=density, max_volume=maxVolume,
                                                                compliance_loss=compliance_loss,
                                                                scaler_mode='clip', constant=volume_cap,
                                                                mode=volume_constraint_satisfier)
                    compliance_loss = compliance_loss + volume_loss

                compliance_loss.backward()

                # save loss values for plotting
                compliance_loss = compliance_loss.detach().item()
                compliance_loss_array_res.append(continuous_compliance)
                log('Total Steps: {:d}, Resolution Steps: {:d}, Compliance loss {:.6f}, '
                                 'Training loss {:.6f}, Volume {:.7f}\n'.format(
                                     actual_steps, step, continuous_compliance, compliance_loss,
                                     density.detach().mean().item()))
                return compliance_loss

            optim.step(closure)

            # reduce LR if no reach plateau
            if use_scheduler is not None:
                if use_scheduler == 'reduce_lr_on_plateau':
                    scheduler.step(compliance_loss_array_res[-1])
                else:
                    scheduler.step()

            with torch.no_grad():
                if (step+1) % ckp_step == 0:
                    title_ = append_path[:-1] if experiment_id is None else experiment_id
                    title_ = '{}_iter{}'.format(title_, step)
                    utils.save_weights(model=model, step=step, optim=optim,
                                    title=title_, save=save_model, path=log_weights_path)

                    density = model(model_input)
                    if is_volume_constraint_satisfier_hard:
                        density = fem.satisfy_volume_constraint(density=density, max_volume=maxVolume, compliance_loss=None,
                                                                mode=volume_constraint_satisfier, projection=projection_filter)
                    else:
                        density = torch.clamp(density, min=0., max=1.)
                    utils.save_for_interactive_vis(density, gridDimensions, title_, visualize, path=log_image_path)
                    utils.save_densities(density if dimension == 2 else tps, gridDimensions, title_,
                                         save_density, True, path=log_densities_path)

        compliance_loss_array.extend(compliance_loss_array_res)

        # test model with for res idx
        with torch.no_grad():
            density = model(model_input)
            if is_volume_constraint_satisfier_hard:
                density = fem.satisfy_volume_constraint(density=density, max_volume=maxVolume, compliance_loss=None,
                                                        mode=volume_constraint_satisfier, projection=projection_filter)
            else:
                density = torch.clamp(density, min=0., max=1.)

            # loss of conversion to binary by thresholding
            binary_compliance_loss = utils.compute_binary_compliance_loss(density=density, top=top,
                                                                        loss_engine=voxelfem_engine)

            # visualization and saving model
            grid_title = ''.join(str(i)+'x' for i in gridDimensions)[:-1]
            maxVolume_np = maxVolume.detach().cpu().numpy()
            title = str(experiment_id)+'_FF(HC'+str(is_volume_constraint_satisfier_hard)+')_s'+str(scale)+'_'+grid_title+'_'+str(idx+1)+'x'+str(actual_steps)
            title +=  problem_name+'_Vol'+str(maxVolume_np)
            title = visualizations.loss_vis(compliance_loss_array_res, title, True, path=log_loss_path,
                                            ylim=np.max(compliance_loss_array_res) if np.max(compliance_loss_array_res) < 1000 else 1000)

    # recording run time
    execution_time = time.perf_counter() - start_time
    log('Overall runtime: {}\n'.format(execution_time))

    # now query for max resolution after training finished
    test_resolution = max_resolution
    sample_domain = utils.cell_center_domain(test_resolution) if dimension == 2 else domain
    dataset = MeshGrid(sidelen=test_resolution, domain=sample_domain, flatten=False)
    dataloader = DataLoader(dataset, batch_size=1, pin_memory=True, num_workers=0)
    model_input = next(iter(dataloader))
    if torch.cuda.is_available():
        model_input = model_input.cuda()

    # topopt (via VoxelFEM-Optimization-Problem)
    constraints = [pyVoxelFEM.TotalVolumeConstraint(maxVolume.item())]
    uniformDensity = maxVolume.item()
    tps = initializeTensorProductSimulator(
        orderFEM, domainCorners, test_resolution, uniformDensity, E0, Emin, SIMPExponent, MATERIAL_PATH, BC_PATH)
    if use_multigrid:
        objective = pyVoxelFEM.MultigridComplianceObjective(tps.multigridSolver(multigrid_levels))
        objective.tol = 1e-4
        objective.mgIterations = 1
        objective.fullMultigrid = True
        objective.zeroInit = False
        objective.mgSmoothingIterations = 2
    else:
        objective = pyVoxelFEM.ComplianceObjective(tps)
    top = pyVoxelFEM.TopologyOptimizationProblem(tps, objective, constraints, [])

    if torch.cuda.is_available():
        maxVolume = maxVolume.cuda()
    voxelfem_engine = VoxelFEMFunction.apply

    with torch.no_grad():
        model.eval()
        density = model(model_input)
        if is_volume_constraint_satisfier_hard:
            density = fem.satisfy_volume_constraint(density=density, max_volume=maxVolume, compliance_loss=None,
                                                    mode=volume_constraint_satisfier, projection=projection_filter)
        else:
            density = torch.clamp(density, min=0., max=1.)

    # loss of conversion to binary by thresholding
    binary_compliance_loss = utils.compute_binary_compliance_loss(density=density, top=top,
                                                                  loss_engine=voxelfem_engine)
    if torch.cuda.is_available():
        density = density.cpu()
    compliance_loss = voxelfem_engine(density.flatten(), top)
    log('Final step, Compliance loss {:.6f}, Binary Compliance loss {:.6f}, Volume {:.7f}\n'.format(
        compliance_loss.item(), binary_compliance_loss.item(), density.mean().item()))
    maxVolume_np = maxVolume.detach().cpu().numpy()
    grid_title = ''.join(str(i)+'x' for i in test_resolution)[:-1]
    title = str(experiment_id)+'_FF(HC'+str(is_volume_constraint_satisfier_hard)+'_test)_s'+str(scale)+'_'+grid_title+'_'+str(actual_steps)
    title += problem_name+'_Vol'+str(maxVolume_np)
    utils.save_densities(density if dimension == 2 else tps, test_resolution, title,
                         save_density, True, path=log_densities_path)
    utils.save_for_interactive_vis(density, test_resolution, title, visualize, path=log_image_path)
    title = title.replace('test', 'overall')
    compliance_loss_array.append(compliance_loss)
    title = visualizations.loss_vis(compliance_loss_array, title, True, path=log_loss_path,
                                    ylim=np.max(compliance_loss_array) if np.max(compliance_loss_array) < 1000 else 1000)
    utils.save_weights(model, append_path[:-1] if experiment_id is None else experiment_id, save_model, path=log_weights_path)
    if torch.cuda.is_available():
        log('CUDA peak allocated {:.1f} MiB, peak reserved {:.1f} MiB\n'.format(
            torch.cuda.max_memory_allocated() / 2**20, torch.cuda.max_memory_reserved() / 2**20))

    return TrainingResult(
        compliance=compliance_loss.item(),
        binary_compliance=binary_compliance_loss.item(),
        volume=density.mean().item(),
        steps=actual_steps,
    )
