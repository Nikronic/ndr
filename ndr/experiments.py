"""Small experiment workflows assembled from the public trainer."""

import csv
from dataclasses import replace
from pathlib import Path

from .training import train


def sweep(config, sigmas, output_dir):
    """Train a sequence of Fourier scales and record completed runs in a CSV."""
    configs = [replace(config, sigma=sigma, run_id=f"sigma-{sigma:g}") for sigma in sigmas]
    names = {config.run_id for config in configs}
    if not configs or len(configs) != len(names):
        raise ValueError("sweep requires at least one sigma and unique run names")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    results = []
    with (output_dir / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("sigma", "grid", "steps", "compliance", "volume", "manifest"))
        stream.flush()
        for case in configs:
            result = train(case, output_dir / case.run_id)
            writer.writerow((
                case.sigma, "x".join(map(str, result.grid)), result.steps, result.compliance,
                result.volume, result.manifest.relative_to(output_dir),
            ))
            stream.flush()
            results.append(result)
    return results
