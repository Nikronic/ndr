# Historical scripts

These are research notes, one-off evaluation scripts, and cluster launchers from the original layout. Use the supported package and reproduction commands for current runs.

| Historical use | Current entry point |
|---|---|
| `training/train_xdg.py` | `python -m ndr train` |
| `training/train_voxelfem.py` | `python -m ndr voxel` |
| Fourier checkpoint evaluation | `ndr.sample` for density or `reproduction/upsample.py` for the archived comparison |
| Saved voxel density inspection | `ndr.load_result` or `ndr.io.density.read_legacy_density` |
| Independent FEM measurements | `reproduction/report.py` and the [manual checks](../README.md) |

The archived scripts retain their original imports and machine-specific paths as research context. The current [environment and experiment commands](../README.md) use the bundled VoxelFEM and the installable `ndr` package.
