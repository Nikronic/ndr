# Reduced-grid reproduction

The experiments use the VoxelFEM and MeshFEM code bundled at repository commit `8deafaf`. The paper’s 2D runs use direct sparse Cholesky solves. The reduced runs use that same path with `--mgl 0` and preserve the original problem JSON, boundary conditions, material, SIMP settings, and seed. The neural network uses CUDA. The elasticity solve and sensitivities stay on the CPU. [Paper](https://doi.org/10.1145/3485114.3485124)

## Outputs

The reduced Figure 6 comparison uses continuous compliance from an independent direct solve of each saved field. Lower is better at a matched volume.

| Problem | Reduced grid | Target volume | ENDR J | Voxel OC J | Paper ENDR / voxel J at published grid |
| --- | ---: | ---: | ---: | ---: | ---: |
| MBB beam | 90 × 30 | 0.30 | 292.552 | 379.456 | 285.7 / 316.7 |
| Roof | 36 × 36 | 0.40 | 3.127 | 3.940 | 2.731 / 2.905 |
| Bridge | 60 × 30 | 0.40 | 10.547 | 11.479 | 9.732 / 9.785 |

[Paper, Figure 6](https://nikronic.com/assets/pdf/toftndr.pdf#page=7)

On the 90 × 30 MBB grid, σ 6 had the lowest continuous compliance in the sweep. The σ 7 and 13 designs showed more alternating 2 × 2 neighborhoods after thresholding. In the 120 × 40 voxel sweep, radius 0 produced alternating neighborhoods and radius 1 eliminated them. The 150 × 50 MBB run with σ 6 reached J = 285.100 at volume 0.299984.

After aligning binary fields to the 150 × 50 reference grid, the 90 × 30 to 150 × 50 overlap (IoU) was 0.940 at σ 2 and 0.699 at σ 6. The higher-frequency topology was more sensitive to the coarsest grid. [Mesh comparison data](results/figure4.csv)

The density-space OC runs reached compliance of 362.098 to 396.148, above direct ENDR on the same MBB mesh. A raw-field diagnostic in the reduced neural upsampling pilot showed that directly querying the 90 × 30 source at 204 × 68 and σ 9 gave J = 1133.980 at volume 0.275821. The initial voxel objective after filtering was 616.611, and voxel OC finished at 354.527. The change during OC was 262.084.

- [Run table](results/runs.csv) gives compliance, volume, binary compliance, runtime, and measured PyTorch GPU allocation where captured.
- [Density arrays](results/densities.npz) contains final 2D fields indexed by run ID, with density in `[0, 1]` and array order `[y, x]` up to floating-point roundoff.
- [Frequency sweep](results/figure2.png), [smoothing comparison](results/figure3.png), [mesh comparison](results/figure4.png), and [2D benchmarks](results/figure6.png) show the generated structures. [Mesh comparison data](results/figure4.csv)
- [Reduced neural upsampling pilot](results/figure5.csv) records both initial compliance measurements, final voxel compliance, and the stopping criterion. In that historical CSV, `filtered_compliance_reduction` is the voxel start-to-finish metric. [Pilot plot](results/figure5.png)
- [Neural upsampling on the paper grids](results/figure5-neural-paper-grids.csv) contains all 54 compliance and volume comparisons. [Plot](results/figure5-neural-paper-grids.png) · [Best grid for each σ](results/figure5-neural-best-by-sigma.csv) · [Best σ for each grid](results/figure5-neural-best-by-grid.csv)
- [Bicubic comparison](results/figure5-bicubic-paper-grids.csv) records the alternative interpolation experiment. [Plot](results/figure5-bicubic-paper-grids.png)
- [Density-space OC](results/figure10.png) covers the four settings in Figure 10. The corresponding CSV and NPZ files in [results](results/) hold iteration histories and final designs.
- [Run logs](runs/) contain the training commands, settings, and iteration diagnostics. The local `artifacts/` tree contains checkpoints, VTK files, and original density exports. The dense binaries in that tree are Git-ignored. [Native build and Python setup logs](setup/)

## Recreate the environment

Use Linux x86-64, GCC 13 and Ninja for the commands below. The successful run used uv 0.6.8 and uv-managed CPython 3.7.9. The Python numerical packages use the repository’s historical release versions where applicable. OpenCV reports 3.4.2 from the PyPI 3.4.2.17 wheel. PyEVTK was absent from the environment export, so the reproduction pins 1.1.1 for VTK writing.

```bash
reproduction/setup/prepare_python.sh cpu
reproduction/setup/prepare_python.sh cuda
```

For an offline setup with an existing UV cache, set `UV_OFFLINE=1` and `NDR_TORCH_WHEEL` to the absolute path of a local wheel. The setup checks it against the pinned checksum for the selected CPU or CUDA variant. [Pinned wheel checksums](setup/torch-wheels.sha256)

Setup installs NDR into the selected UV environment in editable mode. To update an existing environment, run the following from the repository root and use its `bin/ndr` command from any directory. Substitute `/tmp/ndr-paper-cuda/bin/python` for the CUDA environment.

```bash
UV_CACHE_DIR=/tmp/ndr-uv-cache uv pip install --python /tmp/ndr-paper-cpu/bin/python --no-deps --editable .
```

For a Python wheel, run `uv build --wheel --python /tmp/ndr-paper-cpu/bin/python` and install the wheel with `uv pip install --no-deps --python /path/to/pinned-env/bin/python dist/ndr_topopt-0.1.0-py3-none-any.whl`. Build from a checkout. For native solves from the installed wheel, set `NDR_VOXELFEM_ROOT=/absolute/path/to/checkout/VoxelFEM`. The wheel includes problem JSON and boundary conditions, and uses the separately built native tree for bindings and materials.

The C++ build needs CMake 3.18.2, Boost 1.73.0, SuiteSparse 4.5.6, and the normal build-time dependencies declared by the vendored MeshFEM CMake files. The temporary Conda prefix below supplied the native tooling and libraries. uv manages the interpreters and Python environments used by all experiment commands.

The native CMake, Boost, and SuiteSparse releases match the environment export. Their package build strings differ, and the SuiteSparse binary used OpenBLAS 0.3.25. [Resolved native packages](setup/native-versions.txt)

```bash
CONDA_PKGS_DIRS=/tmp/ndr-conda-pkgs mamba create -y -p /tmp/ndr-py37 \
  -c conda-forge -c defaults --no-channel-priority \
  'cmake=3.18.2=h3f3948e_0' 'libboost=1.73.0=h28710b8_12' \
  'suitesparse=4.5.6=h717dc36_1204' 'metis=5.1.0=h86e3903_1008' \
  'libblas=3.9.0=20_linux64_openblas' 'libopenblas=0.3.25=pthreads_h413a1c8_0' \
  'tbb=2020.3=hfd86e86_0'
reproduction/setup/build.sh
```

`NDR_NATIVE_PREFIX` and `NDR_PYTHON` can override the native and interpreter paths. The build downloads the pinned third-party libraries declared by MeshFEM, including Eigen 3.3.7, nlohmann JSON 3.1.2, and pybind11 2.6.1. The dependency list lives in [MeshFEMDownloadExternal.cmake](../VoxelFEM/3rdparty/MeshFEM/cmake/MeshFEMDownloadExternal.cmake).

Use `/tmp/ndr-paper-cpu/bin/python -m ndr check` to check the native imports before a run. For CUDA, use the pinned CUDA interpreter and pass `--device cuda` with the driver path configured as shown below.

## Manual voxel API smoke checks

Run this from the checkout after setting up the pinned CPU environment and bundled bindings. Each case takes ten OC steps with direct FEM and a radius-one filter. MBB at 90 × 30 checks the native optimizer and output writing through the preset. Bridge at 24 × 12 uses the same API with the bundled Bridge problem and a 0.40 volume target. The command reloads both manifests and checks the preview and density array. It creates a fresh directory under the ignored `reproduction/artifacts/` tree and prints the paths.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 MESHFEM_NUM_THREADS=2 \
  MPLBACKEND=Agg MPLCONFIGDIR=/tmp/ndr-matplotlib \
  /tmp/ndr-paper-cpu/bin/python -m reproduction.voxel_smoke
```

The Bridge values come from the [archived ten-step OC run](runs/smoke-bridge2d-oc.log). Both cases are workflow checks. Use the paper-grid replay below for numerical verification of structural ENDR changes.

## Python refactor regression gates

Use fast tests for small refactors. For a structural checkpoint, compare the first 100 steps of one archived paper case. Rotate between the six completed 300 × 100 Figure 2 cases and the two completed 450 × 150 Figure 4 cases. The 90 × 30, σ = 2, ten-step preset checks setup and artifact writing. Run training and independent FEM checks manually.

Check the callable trainer through the existing CLI with the **first 100 steps of Figure 2, 300 × 100, σ = 2**. The baseline uses seed 88, Adam at `1e-5`, 1,024 Fourier samples, four linear layers with hidden width 256, a volume budget of 0.30, and direct FEM. The first step recorded compliance loss **693.579590**, training loss **1174.751465**, and volume **0.5744181**. [Archived run](runs/mbb-300x100-s2.log)

From the repository root, use the existing UV CUDA environment and pinned native build. Choose a fresh output directory for each replay.

```bash
export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
/tmp/ndr-paper-cuda/bin/python -m reproduction.replay_paper_case \
  mbb-300x100-s2 reproduction/artifacts/refactor-gates/training-entry-s2-100 --steps 100
```

The short command compares compliance loss, training loss, and volume at each step exactly as logged. It records progress in `training.log` and writes the initial values, number of matching steps, and first difference if any to `result.json`. Keep the replay log and report in the ignored `reproduction/artifacts/refactor-gates/` directory.

To reproduce the final paper result, use a fresh output directory and pass `--full`. That mode independently solves the exported density and compares it with the published compliance. The paper limits allow up to 2% lower or 1% higher compliance and volume within 0.0005 of 0.30. Use `--help` to see the archived case IDs.

For example, the **Figure 2, 300 × 100, σ = 4** case uses the paper configuration and its archived run as the regression reference. [Archived run](runs/mbb-300x100-s4.log)

```bash
export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
/tmp/ndr-paper-cuda/bin/python -m reproduction.replay_paper_case \
  mbb-300x100-s4 reproduction/artifacts/refactor-gates/modular-training-s4-100 --steps 100
```

For the shared ENDR and voxel solver setup change, use the next archived **Figure 2** case at **300 × 100 and σ = 6**. This replay exercises the shared direct FEM path. The ten-step voxel smoke command above separately checks the native OC entry point and output wiring. [Archived σ = 6 run](runs/mbb-300x100-s6.log)

```bash
export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
/tmp/ndr-paper-cuda/bin/python -m reproduction.replay_paper_case \
  mbb-300x100-s6 reproduction/artifacts/refactor-gates/shared-solver-s6-100 --steps 100
```

For the package reorganization, run **Figure 2 at 300 × 100 and σ = 5** after reinstalling the CUDA editable package. The replay now launches `python -m ndr train` with the archived arguments and compares the first 100 rows. Also rerun the [manual MBB and Bridge smoke checks](#manual-voxel-api-smoke-checks) to verify native asset lookup and output paths. [Archived σ = 5 run](runs/mbb-300x100-s5.log)

```bash
export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
/tmp/ndr-paper-cuda/bin/python -m reproduction.replay_paper_case \
  mbb-300x100-s5 reproduction/artifacts/refactor-gates/package-layout-s5-100 --steps 100
```

The fast tests exercise the CLI, sweep, and replay harness with stubs and compare CPU inference with the frozen Figure 2 and Figure 4 fields. Discover them under `reproduction/tests/` to run the suite without training or FEM. The tests that run the native solver live under `reproduction/manual_tests/`.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /tmp/ndr-paper-cpu/bin/python -m unittest discover -s reproduction/tests
```

## Figure 2 acceptance before cleanup

The paper's Figure 2 uses 300 × 100 and σ 2, 4, 5, 6, 7, and 13. All six cases are archived. The MBB plots labeled 90 × 30 are reduced-resolution experiments. Run the following manually from the repository root to verify Figure 2. The checker can use the frozen fields from a checkout without `artifacts/`. To retrain from scratch, use a separate working copy and move its six Figure 2 logs and its `reference/` directory aside before running the training command. [Paper, Figure 2](https://nikronic.com/assets/pdf/toftndr.pdf#page=5)

```bash
export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export NDR_DEVICE=cuda NDR_PYTHON=/tmp/ndr-paper-cuda/bin/python
reproduction/suite.sh figure2-paper

# Six independent direct FEM checks and the paper-grid comparison plot.
export MPLCONFIGDIR=/tmp/ndr-matplotlib
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESHFEM_NUM_THREADS=1
/tmp/ndr-paper-cpu/bin/python reproduction/verify_figure2.py

# Frozen regression checks for the cleanup stage.
/tmp/ndr-paper-cpu/bin/python -m unittest discover -s reproduction/manual_tests
```

The Figure 2 checker verifies the logged settings and solves each saved density field again. It writes `results/figure2-paper-grid.csv` and `results/figure2-paper-grid.png`. Each case may have up to 1% higher or 2% lower compliance than the rounded published value and must be within 0.0005 of the target volume. A larger improvement calls for review of the problem setup and objective measurement. Review the six topologies against the paper before accepting a new reference. A failed gate leaves the comparison files for diagnosis.

All six paper-grid cases passed. The largest increase was 0.86% at σ 5. At σ 7, the reproduced topology has fewer thin internal members and compliance fell from 290.5 to 287.852 (0.91%). The six plots reproduce the progression from simple to more detailed designs. The frozen regression values come from the reproduced runs. [Comparison plot](results/figure2-paper-grid.png) · [Frozen metrics](reference/figure2-metrics.csv)

On a pass, the checker records the six density fields and measured values under `reference/`. That directory already preserves the final 300 × 100 source checkpoints used by the paper-resolution neural sweep and the three density stages for the σ 13 transfer to 900 × 300. Keep these fixtures, the paper-grid CSVs and plots, run logs, and replay commands in the verification commit on `modernize`. The ignored `artifacts/` folder holds local intermediate checkpoints, VTK files, and bulk density exports. It can be copied elsewhere in full if those intermediate states are needed.

The tests cover coordinate placement, the historical compliance sensitivity, frozen paper checkpoints and FEM values, the σ 13 fine field and compliance, and the saved upsampling experiment's grid coverage, volume, convergence, and compliance definitions. Run the paper acceptance checks without FEM with `python3 -m unittest discover -s reproduction/tests -p test_paper_figures.py` and the saved upsampling checks with `python3 -m unittest discover -s reproduction/tests -p test_saved_results.py`. During cleanup, run the frozen tests and configured 2D/3D smoke cases before replacing fixtures, and keep deliberate numerical corrections separate from behavior-preserving refactors.

## Figure 4 acceptance before cleanup

Figure 4 compares independently trained MBB designs at fixed σ across three grids. Train a fresh ENDR on each grid for each σ. The reduced-grid `figure4` suite remains a smoke check. Figure 5's fine-grid samples use a 300 × 100 checkpoint and belong to the upsampling experiment. [Paper, Figure 4](https://nikronic.com/assets/pdf/toftndr.pdf#page=5)

| σ | Published J at 450 × 150 | Logged J at 450 × 150 | Published J at 600 × 200 | Published J at 750 × 250 |
|---|---:|---:|---:|---:|
| 6 | 286.9 | 286.112 | 287.9 | 287.8 |
| 2 | 304.2 | 304.459 | 304.7 | 305.3 |

Both 450 × 150 runs passed the compliance and volume checks using the final FEM measurements in the training logs. The design panels visually reproduce the simple truss at σ 2 and the finer interior members at σ 6. The 600 × 200 batch was stopped and the larger grids are pending. The frozen 450 × 150 baseline records both logs, fields, and checkpoints. [Panel comparison](results/figure4-450x150-logged-paper-grid.png) · [Frozen metrics](reference/figure4-450x150-logged-metrics.csv)

To recheck the archived settings, objectives, and density volumes without a new solve, run `/tmp/ndr-paper-cpu/bin/python reproduction/verify_figure4.py --width 450 --logged-only`. The fast tests validate the saved metrics, log provenance, and sampled fields from the frozen models. The manual numerical tests independently solve the archived fields.

The following manual commands replay the remaining grids sequentially from the repository root with the pinned environments prepared above. Each completed run log records peak host RSS and PyTorch GPU allocation. If a run fails for lack of memory, preserve its log elsewhere before retrying that width.

```bash
export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export NDR_DEVICE=cuda NDR_PYTHON=/tmp/ndr-paper-cuda/bin/python
reproduction/suite.sh figure4-paper 600 750

export MPLCONFIGDIR=/tmp/ndr-matplotlib
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESHFEM_NUM_THREADS=1
/tmp/ndr-paper-cpu/bin/python reproduction/verify_figure4.py
```

The default verifier checks all six run settings and independently solves each exported density on its training grid. Use `--width 450` for an independent check of just the archived pair. Both verification modes apply the Figure 2 limits of up to 2% lower or 1% higher compliance and volume within 0.0005 of 0.30. For the full figure, review `results/figure4-paper-grid.png` against the published panel, including whether the main members and connections persist within each fixed-σ row. The CSV and plot are written even when the numerical check fails.

On a full numerical pass the verifier saves `reference/figure4-fields.npz`, `reference/figure4-metrics.csv`, and the six final checkpoints under `reference/checkpoints/`. The current regression suite exercises the two 450 × 150 cases. Run `/tmp/ndr-paper-cpu/bin/python -m unittest discover -s reproduction/manual_tests` with the environment above to include the manual numerical checks.

## Replay the experiments

Start at the repository root in a fresh reproduction output tree. Run IDs are unique. Each command that uses `run.sh` writes its argument vector and thread settings to the run log.

```bash
reproduction/suite.sh smoke-oc
reproduction/suite.sh figure3
reproduction/suite.sh figure6-oc

# On this WSL laptop the CUDA driver is exposed through /usr/lib/wsl/lib.
export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export NDR_DEVICE=cuda NDR_PYTHON=/tmp/ndr-paper-cuda/bin/python
reproduction/suite.sh smoke-endr
reproduction/suite.sh figure2
reproduction/suite.sh figure4
reproduction/suite.sh figure6-endr
NDR_VOLUME_CAP=paper reproduction/suite.sh figure6-endr
```

The main neural runs use 5,000 Adam steps, four linear layers with the checkout’s `--nl 4` convention, width 256, 1,024 Fourier samples, and learning rate `1e-5`. Voxel OC runs use 1,500 steps, matching the historical logs stored in the checkout. The 90 × 30 MBB sweep also includes σ 9 for the upsampling experiment. The fixed-σ comparison reuses the 90 × 30 runs and retrains independently on 120 × 40 and 150 × 50.

The earlier neural upsampling pilot used the 90 × 30 models and nine target meshes up to 270 × 90. The driver queries the network at fine-grid cell centers in that mode. Both upsampling modes run voxel OC with radius-1 smoothing and the existing tanh projection. The specified stopping tolerance on the mean squared change in design variables is `1e-7`. The pilot used a 3,000-step cap and retried its single capped case at 12,000 steps.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESHFEM_NUM_THREADS=1
/tmp/ndr-paper-cpu/bin/python reproduction/upsample.py --method neural --max-steps 12000

for setting in '2 50' '7 50' '13 50' '13 4'; do
  read -r sigma mse_steps <<< "$setting"
  /tmp/ndr-paper-cuda/bin/python reproduction/density_space_oc.py \
    --sigma "$sigma" --mse-steps "$mse_steps" --device cuda
done

/tmp/ndr-paper-cpu/bin/python reproduction/check_gradient.py
/tmp/ndr-paper-cpu/bin/python reproduction/report.py
```

## Upsampling on the Figure 5 grids

The source is a separately trained 300 × 100 MBB density field for each of the paper's five scales (σ 2, 4, 6, 7 and 9) and the additional σ 13 sweep. Each model uses the same ENDR settings as the reduced MBB sweep. Train once per σ and evaluate the trained ENDR at cell centers on the control grid 300 × 100 and the eight finer grids 375 × 125, 450 × 150, 525 × 175, 600 × 200, 675 × 225, 750 × 250, 825 × 275 and 900 × 300. Section 5.3 specifies direct ENDR queries for the main Figure 5 procedure and describes bicubic interpolation as a tested variant. [Paper, Section 5.3 and footnote 1](https://nikronic.com/assets/pdf/toftndr.pdf#page=6)

The bicubic variant aligns cell centers via `align_corners=False`. Values outside [0, 1] are clipped before entering VoxelFEM, and the clipped fraction and material volume are saved. The initial voxel objective is measured after loading the interpolated densities into the filtered voxel problem, before the first OC update. Use **`oc_compliance_reduction = oc_start_compliance - oc_final_compliance`** for the frequency comparison. The raw interpolated objective is a diagnostic of what the filters changed. Both voxel objectives use the same target grid, material, loads, supports, and filter settings. Voxel OC targets volume 0.30 and the CSV records the actual volume at both ends.

```bash
export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export NDR_DEVICE=cuda NDR_PYTHON=/tmp/ndr-paper-cuda/bin/python
reproduction/suite.sh figure5-source
reproduction/suite.sh figure5-source 13

export MPLCONFIGDIR=/tmp/ndr-matplotlib
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESHFEM_NUM_THREADS=1
/tmp/ndr-paper-cpu/bin/python reproduction/upsample.py --paper-grids \
  --workers 10 --max-steps 3000 --output reproduction/results/figure5-neural-paper-grids.csv
/tmp/ndr-paper-cpu/bin/python reproduction/upsample.py --paper-grids --scales 13 \
  --workers 9 --max-steps 3000 --resume-output --output reproduction/results/figure5-neural-paper-grids.csv
/tmp/ndr-paper-cpu/bin/python reproduction/report.py
```

### Run the σ = 13 extension manually in this workspace

The σ = 13 source training finished successfully, and its 300 × 100 density field is saved. From the repository root, run the following to evaluate the trained ENDR on the nine Figure 5 grids and measure the compliance change during voxel OC. The 300 × 100 case is the control. The sweep tests whether σ = 13 favors a larger target than the earlier scales.

```bash
export MPLCONFIGDIR=/tmp/ndr-matplotlib
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESHFEM_NUM_THREADS=1
/tmp/ndr-paper-cpu/bin/python -u reproduction/upsample.py --method neural --paper-grids --scales 13 \
  --workers 9 --max-steps 3000 --resume-output \
  --output reproduction/results/figure5-neural-paper-grids.csv
/tmp/ndr-paper-cpu/bin/python -c 'from reproduction.report import plot_upsampling; plot_upsampling()'
```

The neural CSV already contains all nine σ = 13 cases. The sweep command appends missing cases and skips completed ones. To run the bicubic extension, change `--method neural` to `--method bicubic`, use `results/figure5-bicubic-paper-grids.csv` under `reproduction/`, and call `plot_upsampling("bicubic")`. The last command draws the plot and updates its ranking tables from the CSV without running FEM. The GPU source-training command in the previous block is for a fresh workspace.

Run training and simulation pipelines manually. For future changes that need either pipeline, record the command, its purpose, and the expected outputs here.

The plots use the paper's symbols `grid_s` for the source, `grid_t` for the target, and `J_diff` for the compliance change. The main panel shows the change between the initial and final voxel objectives, with a star at the smallest gap at each target grid. The companion panel shows the absolute gap from the raw upsampled field to the final voxel objective, with a diamond at each σ's best finer grid. The per-σ summary gives the minima with the 300 × 100 control included and among the finer grids alone.

The command-session time limit interrupted two source runs and the first voxel batch. The source runs were restarted from seed 88 in separate jobs with checkpoints every 500 steps. The voxel batch resumed by retaining the completed rows and starting the missing cases. The driver now also checkpoints the active voxel design variables every 50 steps. Use `--resume-output` with the same CSV and settings to continue an interrupted batch. On an in-case restart, the native optimizer starts a fresh multiplier bracket from the saved design. [Interrupted run logs](setup/interrupted-runs/)

All 54 neural upsampling cases reached the `1e-7` design-change tolerance. The longest took 516 OC steps, and the final volume of every case matched 0.30 to within `1e-6`. The table selects among the eight finer grids.

| σ | Best finer grid by voxel start-to-finish change | Voxel change | Best finer grid by absolute raw-to-final gap | Raw gap |
|---:|---|---:|---|---:|
| 2 | 375 × 125 | 9.480 | 375 × 125 | 0.669 |
| 4 | 375 × 125 | 4.984 | 675 × 225 | 0.423 |
| 6 | 375 × 125 | 4.904 | 750 × 250 | 0.093 |
| 7 | 675 × 225 | 5.869 | 825 × 275 | 0.248 |
| 9 | 675 × 225 | 8.134 | 900 × 300 | 0.403 |
| 13 | 900 × 300 | 11.461 | 825 × 275 | 0.601 |

The best finer grid for each trained design shifts from 375 × 125 for σ 2–6 to 675 × 225 for σ 7–9 and 900 × 300 for σ 13. Choosing a larger σ lets the coarse-grid ENDR represent details suited to a finer grid. To generate that fine design, train on the coarse grid and evaluate the frozen network at the fine-grid cell centers. The fine-grid FEM solve and voxel optimization in this experiment measure how well the generated design transfers. [Neural results](results/figure5-neural-paper-grids.csv) · [Best grid for each σ](results/figure5-neural-best-by-sigma.csv)

### Cost of generating the 900 × 300 design

Training at 300 × 100 with σ = 13 and sampling directly at 900 × 300 produced **11.5% lower compliance in 78% less wall time** than the observed 900 × 300 voxel OC run. ENDR trained on **30,000 elements**, one ninth of the fine grid's **270,000 elements**. The voxel run used uniform initialization, radius-1 smoothing, and a direct solver. Both runs used the MBB problem with a volume budget of 0.30.

| Method | Wall time | Compliance on 900 × 300 | Peak host RSS |
|---|---:|---:|---:|
| ENDR training and fine-grid sampling | 11 min 22 s | 290.884 | 5.31 GiB |
| Uniform-start voxel OC until stopped | 50 min 46 s | 328.703 | 1.86 GiB |

Voxel OC was stopped manually after 2,824 steps. Its best logged compliance was also the last logged value, and it stayed above the ENDR target throughout the run. The comparison reports time spent up to the stop and makes no estimate of time to target. ENDR finished at volume 0.29870 and spent 11 min 13 s training plus 9.76 s in a separate CPU sampling process. Peak host RSS was 4.12 GiB for training and 5.31 GiB for sampling, so the end-to-end peak is the larger of those two values. Training also used 598.7 MiB peak PyTorch GPU allocation. [Voxel trace and resource log](runs/mbb-900x300-uniform-to-endr13.log) · [ENDR training log](runs/mbb-300x100-s13.log) · [Sampling log](setup/endr13-900x300-inference-time.log)

![Compliance and wall time for fine-grid voxel OC and coarse ENDR](results/voxel-vs-endr-900x300.png)

Generate the [comparison figure](results/voxel-vs-endr-900x300.png) and [source table](results/voxel-vs-endr-900x300.csv) from the archived data with `/tmp/ndr-paper-cpu/bin/python reproduction/plot_voxel_endr_comparison.py`. The timing ends when the design is sampled. The separate Figure 5 validation refined that same field to compliance 290.021 at volume 0.30000, a 0.30% reduction. [Fine-grid validation](results/figure5-neural-paper-grids.csv)

```bash
export MPLCONFIGDIR=/tmp/ndr-matplotlib
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/usr/bin/time -v /tmp/ndr-paper-cpu/bin/python - <<'PY'
from time import perf_counter
from pathlib import Path
from reproduction.upsample import sample_neural_field

start = perf_counter()
run = "mbb-300x100-s13"
checkpoint = Path("reproduction/reference/checkpoints") / f"{run}.pt"
density = sample_neural_field(run, (900, 300), checkpoint=checkpoint)
print(f"Checkpoint load and ENDR sampling: {perf_counter() - start:.3f} s")
PY
```

Replay the cold-start voxel baseline manually from the repository root, using a fresh run ID to preserve the stopped run.

```bash
NDR_PYTHON=/tmp/ndr-paper-cuda/bin/python MESHFEM_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  reproduction/run.sh oc mbb-900x300-uniform-to-endr13-replay \
  --prob problems/2d/mbb_beam.json --grid '[900,300]' --v0 .3 \
  --mgl 0 --optim OC --radius 1 --iter 3000 --target-compliance 290.884

rg 'OC target|Final step|Elapsed|Maximum resident' \
  reproduction/runs/mbb-900x300-uniform-to-endr13-replay.log
```

If OC reaches the target, divide its command wall time by coarse ENDR training wall time plus standalone sampling wall time. Compare OC peak host RSS with the larger of the two ENDR host peaks because training and sampling run sequentially. Report ENDR GPU memory separately. If OC reaches the iteration cap first, record its best compliance and the time budget spent.

## Decisions and findings

1. The old CMake setup configured against dependency versions from the checkout. GCC 13 surfaced a legacy TBB name error, a transitive `<cstdint>` assumption, and Eigen SIMD array-bound diagnostics promoted to errors by MeshFEM. The build script confines the changes to compiler options. The first targeted build also exposed imports of `tensors`, `py_newton_optimizer`, and `loads` from the generated MeshFEM Python package. The final target list includes them. [Build logs](setup/)
2. The regular neural entry point hard-coded three coordinate channels and multigrid. It now derives the input size from the mesh and uses direct compliance when `--mgl 0`. The 2D network samples normalized element centers as described in the paper. The 3D smoke path keeps the historical endpoint grid. The 2D visualization exporter now writes a planar VTK grid and density arrays.
3. PyTorch 1.7.0+cu110 successfully executed a CUDA matrix multiplication and backpropagation on the 6,141 MiB RTX 1000 Ada. The neural script now accepts `--device cuda`. Density and compliance move across the CPU/GPU boundary through the autograd graph, with the C++ elasticity solver running on the CPU. [CUDA probe](setup/cuda-probe.log)
4. The Python objective returns twice the bundled half-energy to report `J = fᵀu`. The existing backward path returns the half-energy sensitivity, confirmed by a directional finite difference. The reproduction kept that optimizer behavior. Continuous compliance and total training loss now have separate log fields. [Gradient measurement](setup/compliance-gradient.json)
5. The voxel script formerly reapplied smoothing and projection to physical densities after its binary evaluation. It now restores the pre-evaluation design variables, so its final compliance and density describe the final OC state. The summary recomputes continuous and thresholded compliance from each saved field with a fresh unfiltered direct solver. The legacy voxel binary value in the log still passes the thresholded design through the OC filters, so use `verified_binary_compliance` for direct comparison.
6. The checkout uses a fixed soft volume penalty cap of 1,500. That cap worked for the reduced MBB sweep and left the low-compliance roof and bridge runs gray. The better scaled rule takes `min(J/Lv, J₁/(3 Lv₁))` as described in the paper. The `paper` option applies this rule using the first iteration. The roof and bridge comparison reruns use that rule and the selected scale σ 4. The run logs also retain penalty-cap sensitivity checks.
7. Figure 5 tracks both the direct FEM compliance of the upsampled density and the compliance after the OC filters first act on it. At a reduced resolution a radius of one voxel spans more of the physical domain, so the first filtering step can increase compliance substantially. The signed reduction from the raw sample can therefore be negative even while the OC steps improve its filtered initialization. Of the 45 cases, 44 reached the paper’s tolerance. The σ 7 case at 114 × 38 reached 12,000 steps with a mean squared design-variable change of `7.47e-5`. Its results are marked unconverged.
8. Figure 10 uses the repository MLP and native OC optimizer in a small standalone driver for alternating fitting. The driver uses 128 neurons, 256 Fourier samples, 300 outer updates, learning rate `3e-4`, and an empty density-filter list. Its initial sigmoid bias makes the mean of the initial field approximately the target volume. Figure 6’s external CNN values are available in the published comparison. [Paper](https://doi.org/10.1145/3485114.3485124)
9. The roof’s overlapping x and y support regions trigger a bundled VoxelFEM warning about region traction. The simulator merges the prescribed displacement components and assembles the applied force separately. The warning appears in both methods and in independent verification. [Verification log](setup/final-verification.log)

## Handoff for cleanup

- Centralize the grid, material, BC, solver selection, volume schedule, and run metadata so training and evaluation construct the same problem. Keep the 2D Cholesky and 3D multigrid smoke cases available.
- Give compliance and its gradient one consistent normalization. Keep the measured historical scaling and penalty settings in a compatibility profile if reproducing these runs after the correction.
- Save a nonnegative physical density array and its axis order, domain corners, units, and volume budget as explicit metadata. The legacy `.npy` export is transposed and sign-inverted for display. The NPZ summary already exposes the nonnegative `[y, x]` representation.
- Store the architecture, Fourier matrix, density sampling convention, and volume method in every checkpoint. The current final weights store parameters, scale, and `B`. Architecture arguments and the sampling convention come from the run log and code.
- The legacy evaluation script hard-codes a 3D bridge. The 2D checkpoint loading and grid evaluation in `upsample.py` provide a small verified path to use when generalizing evaluation.
- Add package-level entry points before building an interactive demo. The current scripts assume repository-root execution and use CMake-generated extensions beside the bundled sources. Keep byte-for-byte reference fields and mesh-dependent tolerance checks as separate acceptance data.
