"""Run settings and problem definitions for ENDR."""

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from typing import Optional, Tuple


ROOT = Path(__file__).resolve().parents[1]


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


def repository_path(path):
    path = Path(path)
    return path if path.is_absolute() or path.exists() else ROOT / path


def load_problem(config):
    """Apply the historical ENDR overrides to the problem JSON."""
    problem = json.loads(repository_path(config.problem).read_text())
    if config.grid is not None:
        problem["gridDimensions"] = list(config.grid)
    if config.volume is not None:
        problem["maxVolume"] = [config.volume]
    problem["SIMPExponent"] = 3
    return problem


def mbb_quick(sigma=2):
    """Ten-step MBB smoke run for checking that the workflow is wired up."""
    return ENDRConfig(
        problem=ROOT / "problems/2d/mbb_beam.json", sigma=sigma, grid=(90, 30),
        volume=.3, multigrid_levels=0, width=256, iterations=10,
        learning_rate=1e-5, checkpoint_count=1,
    )


def mbb_paper(sigma=2):
    """Figure 2 training configuration on the pinned CUDA environment."""
    return replace(mbb_quick(sigma), grid=(300, 100), iterations=5000, device="cuda")
