"""Manually exercise the native voxel API on two bundled 2D problems."""

from math import isclose, isfinite
from pathlib import Path
from tempfile import mkdtemp

from ndr import VoxelConfig, load_result, mbb_voxel_smoke, run_voxel


def main():
    artifacts = Path(__file__).resolve().parent / "artifacts"
    artifacts.mkdir(exist_ok=True)
    output = Path(mkdtemp(prefix="voxel-api-smoke-", dir=artifacts))
    bridge = VoxelConfig(
        problem=Path("2d/bridge.json"),
        grid=(24, 12),
        volume=0.40,
        multigrid_levels=0,
        iterations=10,
    )

    for name, config in (("mbb", mbb_voxel_smoke()), ("bridge", bridge)):
        saved = load_result(run_voxel(config, output / name).manifest)
        result = saved.result
        print(f"{name}  J={result.compliance:.6f}  volume={result.volume:.7f}")
        print(result.manifest)
        assert result.steps == config.iterations
        assert result.grid == config.grid
        assert result.preview is not None and result.preview.is_file()
        density = saved.read_density()
        assert density.shape == (config.grid[1], config.grid[0])
        assert isfinite(result.compliance) and result.compliance > 0
        assert isclose(float(density.mean()), result.volume, rel_tol=0, abs_tol=1e-6)
        if name == "bridge":
            assert isclose(result.compliance, 15.174424, rel_tol=0, abs_tol=1e-5)
            assert isclose(result.volume, 0.4000002, rel_tol=0, abs_tol=1e-6)


if __name__ == "__main__":
    main()
