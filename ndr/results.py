"""Data and manifest I/O for completed experiments."""

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Mapping, Optional, Union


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


@dataclass(frozen=True)
class SavedRun:
    result: Union[TrainingResult, VoxelResult]
    settings: Mapping[str, object]
    problem: Mapping[str, object]

    def read_density(self):
        """Read a saved 2D density in positive, height-by-width image order."""
        if self.result.density.suffix != ".npy":
            raise ValueError(f"{self.result.density} is not a 2D NumPy density file")
        from .density_io import read_legacy_density

        return read_legacy_density(self.result.density)


def _read_manifest(path):
    with path.open() as stream:
        return json.load(stream)


def _artifact_path(manifest, value):
    return (manifest.parent / value).resolve() if value is not None else None


def load_result(path) -> SavedRun:
    """Open a result.json and resolve its file paths relative to the manifest."""
    manifest = Path(path).resolve()
    payload = _read_manifest(manifest)
    if "checkpoint" in payload:
        result_type = TrainingResult
        checkpoint = {"checkpoint": _artifact_path(manifest, payload["checkpoint"])}
    else:
        result_type = VoxelResult
        checkpoint = {}
    result = result_type(
        compliance=payload["compliance"],
        binary_compliance=payload["binary_compliance"],
        volume=payload["volume"],
        steps=payload["steps"],
        seed=payload["seed"],
        grid=tuple(payload["grid"]),
        density=_artifact_path(manifest, payload["density"]),
        manifest=manifest,
        preview=_artifact_path(manifest, payload.get("preview")),
        **checkpoint,
    )
    return SavedRun(result, payload["settings"], payload["problem"])


def checkpoint_volume_settings(checkpoint):
    """Read volume metadata only when the sidecar describes this checkpoint."""
    checkpoint = Path(checkpoint).absolute()
    manifest = checkpoint.with_name("result.json")
    if manifest.is_file():
        payload = _read_manifest(manifest)
        if _artifact_path(manifest, payload.get("checkpoint")) == checkpoint.resolve():
            method = payload.get("settings", {}).get("volume_method")
            volumes = payload.get("problem", {}).get("maxVolume")
            return method, volumes[0] if volumes else None
    return None, None


def write_result(result, config, problem):
    """Write the legacy manifest with paths relative to its directory."""
    settings = {key: str(value) if isinstance(value, Path) else value
                for key, value in asdict(config).items()}
    payload = {
        key: os.path.relpath(value, result.manifest.parent) if isinstance(value, Path) else value
        for key, value in asdict(result).items()
    }
    payload["settings"] = settings
    payload["problem"] = problem
    result.manifest.write_text(json.dumps(payload, indent=2) + "\n")
