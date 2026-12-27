"""Data returned by an ENDR training run."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class TrainingResult:
    compliance: float
    binary_compliance: float
    volume: float
    steps: int
    seed: int
    grid: tuple
    checkpoint: Path
    density: Path
    manifest: Path
    preview: Optional[Path]


@dataclass(frozen=True)
class VoxelResult:
    compliance: float
    binary_compliance: float
    volume: float
    steps: int
    seed: int
    grid: tuple
    density: Path
    manifest: Path
    preview: Optional[Path]
