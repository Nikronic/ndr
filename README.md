Official implementation of [Topology Optimization via Frequency Tuning of Neural Design Representations](https://dl.acm.org/doi/abs/10.1145/3485114.3485124) at SCF21.

## Run your first design

Open [`examples/train_2d.py`](examples/train_2d.py) and choose a grid, a Fourier scale (`SIGMA`), and a target material fraction (`VOLUME`). The script starts at **300 × 100, σ = 6, and volume 0.30**. To explore one setting at a time, try σ = 2 or 13 on the same grid, or try 450 × 150 at σ = 6.

![Completed MBB designs at 300 × 100 with σ = 2, 6, and 13, and at 450 × 150 with σ = 6](docs/images/first-run-gallery.png)

All four previews used 5,000 steps and a target material fraction of 0.30. At σ = 6, the recorded CUDA runs took about **10 minutes** at 300 × 100 and **22 minutes** at 450 × 150. Times vary with hardware and thread settings.

After completing the pinned setup, run the script from the checkout. [UV and VoxelFEM setup](reproduction/README.md#recreate-the-environment)

```bash
/tmp/ndr-paper-cuda/bin/python examples/train_2d.py
```

Each run trains a new design. The script prints the paths to its PNG preview and `result.json`. Runs go into numbered folders under `logs/`, so you can change a setting and run the same command again.

### Run the beam from the command line

This command uses the same settings as the Python example. Edit `--grid`, `--sigma`, or `--v0` to try a different grid, Fourier scale, or material fraction.

```bash
/tmp/ndr-paper-cuda/bin/ndr train \
  --prob 2d/mbb_beam.json --grid '[300,100]' --sigma 6 --v0 0.30 \
  --device cuda --mgl 0 --iter 5000 --lr 1e-5 \
  --nn 256 --nl 4 --es 1024 --cs 1 --volume-cap 1500 --output logs
```

If CUDA fails to initialize, run `/tmp/ndr-paper-cuda/bin/ndr check --device cuda` to check the driver and bindings without starting a solve. [CUDA setup](reproduction/README.md#recreate-the-environment)

## Change more settings

The [`ENDRConfig` call in the script](examples/train_2d.py) holds the settings beyond the four at the top. Change these when you want to test the training setup itself.

| Setting | What to edit |
| --- | --- |
| Training budget | `iterations` is the maximum step count. `learning_rate` is the Adam step size. |
| Model size | `embedding_size` is the number of Fourier frequencies. `width` and `layers` set the MLP size. |
| Solver and device | `multigrid_levels=0` selects the direct FEM solver. Positive levels require grid axes divisible by `2**multigrid_levels`. `device` selects CPU or CUDA for the neural model. Use the matching pinned interpreter. |
| Volume penalty | `volume_method` selects the constraint policy. The script uses the default `maxed_barrier` policy and caps its penalty weight with `volume_cap`. |
| Checkpoints | `checkpoint_count` controls how often intermediate checkpoints are written. Pass a saved training checkpoint as `checkpoint` to resume. |

Use `sweep` to compare several σ values. In the example script, import `sweep` in place of `train` and replace the call to `train` and the two `print` lines with the following. Choose a new directory for each sweep. [Sweep API](src/ndr/optimization/experiments.py)

```python
results = sweep(config, (2, 6, 13), "reproduction/artifacts/my-sweep")
for result in results:
    print(result.preview)
```

The sweep trains one design per σ and writes a summary CSV.

## Try your own 2D problem

Start with a copy of the bundled MBB problem and its boundary conditions in your own directory. In this example you keep the supports and move the downward load to the midpoint of the left edge.

```bash
mkdir -p experiments/midpoint-load
cp -n src/ndr/problems/definitions/2d/mbb_beam.json experiments/midpoint-load/problem.json
cp -n src/ndr/problems/bcs/2d/mbb_beam.bc experiments/midpoint-load/load.bc
```

In your copy of `load.bc`, replace the existing `force` entry in `regions` with this object. The `box%` coordinates are relative to the design domain. This box selects the left edge at half the height on either quickstart grid.

```json
{
  "type": "force",
  "value": [0, -1, 0],
  "box%": {
    "minCorner": [-0.0001, 0.4999, 0],
    "maxCorner": [0.0001, 0.5001, 0]
  }
}
```

In your copy of `problem.json`, set `BC_PATH` to `experiments/midpoint-load/load.bc` and `problem_name` to `MidpointLoad`. Paths in this example are relative to the checkout where you launch the script. Use absolute paths if you keep the files elsewhere or launch from another directory.

In `examples/train_2d.py`, set `problem=Path("experiments/midpoint-load/problem.json")` and run the same command. The script's `GRID` and `VOLUME` values override `gridDimensions` and `maxVolume` in the JSON. Change `domainCorners` in the JSON if you want to change the physical domain.

## Use your results and other entry points

Pass the `result.json` path printed by the script to `load_result` to inspect a completed run. Pass its checkpoint to `sample` to evaluate the trained design on another grid.

```python
from ndr import load_result, sample

saved = load_result("logs/weights/ff/exp1/result.json")
print(saved.result.compliance, saved.result.preview)
fine_density = sample(saved.result.checkpoint, (900, 300))
```

Use `ndr train --help` or `ndr voxel --help` for the CLI. The voxel baseline has its own `VoxelConfig` and `run_voxel` API. See the [reproduction guide](reproduction/README.md) for paper comparisons and [setup smoke checks](reproduction/README.md#manual-voxel-api-smoke-checks).

## Reuse the Python components

The installable source lives under [`src/ndr`](src/ndr). Import workflows and configurations from `ndr` or `ndr.optimization`. Import individual components from their packages.

- `ndr.models.MLP` and `ndr.models.functional.fourier_features` provide the Fourier-feature representation. Other architectures live in `ndr.models.siren`, `ndr.models.multihead`, and `ndr.models.convolutional`.
- `ndr.geometry` provides coordinate grids, with datasets and differential operators in its submodules. `ndr.filters` provides stateful PyTorch filters with tensor operations in `ndr.filters.functional`. `ndr.constraints` provides the volume policy and its operations.
- `ndr.fem` provides solver construction and the differentiable compliance operator. Use `ndr.optimization.voxel_solver.optimize_voxels` for direct access to voxel optimization with a supplied initial density or export callback.
- `ndr.problems` loads bundled presets. `ndr.io` provides result metadata, with checkpoint, density, and plotting code in its submodules.

The CLI dispatches into workflows, and workflows use the model, geometry, FEM, and I/O packages. Calling `sample` or `load_result` works without the native solver. For native solves with a wheel install, set `NDR_VOXELFEM_ROOT` to the built `VoxelFEM` directory from this checkout.

## Abstract

>Structural topology optimization seeks to distribute material throughout a design domain in a way that maximizes a certain performance goal. In this work, we solve the topology optimization problem by parameterizing the designs via recently introduced coordinate-based neural networks. Specifically, we show that networks with Fourier feature mapping can achieve state-of-the-art performance. Our method enables the realization of a range of designs using a single mesh via tuning the frequency content of the solutions independently of the finite element discretization grid. This frequency control offers attractive properties, such as mesh-independent results and sub-pixel filtering that leads to appropriate designs for upsampling. We demonstrate our method on the compliance minimization problem, optimizing for the stiffest possible structure within a weight budget for a prescribed set of loads.
