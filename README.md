Official implementation of [Topology Optimization via Frequency Tuning of Neural Design Representations](https://dl.acm.org/doi/abs/10.1145/3485114.3485124) at SCF21.

## Run a 2D experiment

From the checkout, use the [pinned UV environment and bundled VoxelFEM setup](reproduction/README.md#recreate-the-environment). The Python API exposes a quick MBB preset, the paper preset, training, a frequency sweep, and checkpoint sampling.

```bash
/tmp/ndr-paper-cpu/bin/python -m ndr check
/tmp/ndr-paper-cpu/bin/python -m ndr sweep reproduction/artifacts/mbb-smoke
```

The check loads the native bindings without starting a solve. The default sweep is a smoke run at 90 × 30 and σ = 2 for 10 steps. It checks setup and output generation. For the design sweep, use the CUDA interpreter and the paper preset, which uses 300 × 100 and all twelve integer scales from σ = 2 to 13.

```bash
/tmp/ndr-paper-cuda/bin/python -m ndr sweep reproduction/artifacts/mbb-paper --preset paper
```

The paper-grid sweep is also available from Python.

```python
from ndr import mbb_paper, sample, sweep

results = sweep(mbb_paper(), range(2, 14), "reproduction/artifacts/mbb-paper")
fine_density = sample(results[-1].checkpoint, (900, 300))
```

The sweep writes a summary CSV and each run saves a result manifest, density, preview, and checkpoint. The output directory must be new. Sampling works with the pinned Python dependencies alone. Use the first 100 steps of an archived paper case for [refactor verification](reproduction/README.md#python-refactor-regression-gates).

The voxel baseline accepts a separate configuration and writes its density, preview, and manifest in the same run layout. Both optimizers can load a problem preset without changes to the trainer.

```python
from ndr import mbb_voxel_smoke, run_voxel

result = run_voxel(mbb_voxel_smoke(), "reproduction/artifacts/voxel-smoke")
print(result.manifest)
```

The legacy `training/train_voxelfem.py` command still accepts OC, L-BFGS, smoothing radius, and the optional OC compliance target. The Python API exposes the same settings through `VoxelConfig`.

The [manual voxel smoke checks](reproduction/README.md#manual-voxel-api-smoke-checks) exercise the MBB preset and show how to configure the bundled 2D Bridge from Python.

To revisit a completed run, open the printed manifest with `load_result`. Reading its settings and paths only needs Python. Reading the 2D array uses NumPy.

```python
from ndr import load_result

saved = load_result("reproduction/artifacts/voxel-smoke/densities/gt/exp1/result.json")
print(saved.result.compliance, saved.result.preview)
density = saved.read_density()
```

Abstract:
>Structural topology optimization seeks to distribute material throughout a design domain in a way that maximizes a certain performance goal. In this work, we solve the topology optimization problem by parameterizing the designs via recently introduced coordinate-based neural networks. Specifically, we show that networks with Fourier feature mapping can achieve state-of-the-art performance. Our method enables the realization of a range of designs using a single mesh via tuning the frequency content of the solutions independently of the finite element discretization grid. This frequency control offers attractive properties, such as mesh-independent results and sub-pixel filtering that leads to appropriate designs for upsampling. We demonstrate our method on the compliance minimization problem, optimizing for the stiffest possible structure within a weight budget for a prescribed set of loads.
