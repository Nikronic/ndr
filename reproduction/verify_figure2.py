"""Verify the six paper-grid Figure 2 runs and save cleanup reference fixtures."""

import argparse
import csv
import math
import shlex
import shutil
from pathlib import Path

REPRO = Path(__file__).resolve().parent
PAPER_COMPLIANCE = {2: 304.2, 4: 290.9, 5: 288.9, 6: 285.7, 7: 290.5, 13: 284.5}
MAX_RELATIVE_ERROR = 0.01
MAX_RELATIVE_IMPROVEMENT = 0.02
PAPER_OPTIONS = {
    "--prob": "problems/2d/mbb_beam.json",
    "--mgl": "0",
    "--iter": "5000",
    "--nn": "256",
    "--es": "1024",
    "--nl": "4",
}


def accepted(relative_change, volume, max_error=MAX_RELATIVE_ERROR,
             max_improvement=MAX_RELATIVE_IMPROVEMENT):
    return -max_improvement <= relative_change <= max_error and abs(volume - 0.3) <= 5e-4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-relative-error",
        type=float,
        default=MAX_RELATIVE_ERROR,
        help="Largest accepted fraction above rounded published compliance",
    )
    parser.add_argument(
        "--max-relative-improvement",
        type=float,
        default=MAX_RELATIVE_IMPROVEMENT,
        help="Largest accepted fraction below rounded published compliance",
    )
    args = parser.parse_args()
    for name in ("max_relative_error", "max_relative_improvement"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")

    runs = {sigma: f"mbb-300x100-s{sigma}" for sigma in PAPER_COMPLIANCE}
    for sigma, run in runs.items():
        log = REPRO / "runs" / f"{run}.log"
        if not log.is_file():
            raise SystemExit(
                f"Missing successful run {run}. See the Figure 2 commands in reproduction/README.md."
            )
        text = log.read_text()
        if "Exit status: 0" not in text:
            raise SystemExit(f"Run {run} has not completed successfully")
        command = shlex.split(text.splitlines()[0])
        options = dict(zip(command[3::2], command[4::2]))
        if (
            any(options.get(key) != value for key, value in PAPER_OPTIONS.items())
            or float(options.get("--sigma", "nan")) != sigma
            or float(options.get("--v0", "nan")) != 0.3
            or float(options.get("--lr", "nan")) != 1e-5
            or float(options.get("--volume-cap", "nan")) != 1500
            or "--checkpoint" in options
        ):
            raise SystemExit(
                f"Run {run} did not use the documented comparison settings"
            )

    # Import the solver only after checking that all six runs are available.
    import numpy as np
    from report import collect, density_panel

    reference = REPRO / "reference"
    saved = reference / "figure2-fields.npz"
    if saved.is_file():
        with np.load(saved) as saved_fields:
            rows, fields = collect(set(runs.values()), saved_fields=saved_fields)
    else:
        rows, fields = collect(set(runs.values()))
    metrics = {row["run"]: row for row in rows}
    results = []
    for sigma, published in PAPER_COMPLIANCE.items():
        row = metrics[runs[sigma]]
        if row["grid"] != "300x100" or row["method"] != "ENDR":
            raise ValueError(f"{row['run']} must be a 300 × 100 ENDR run")
        value = row["verified_compliance"]
        relative_change = (value - published) / published
        within_tolerance = accepted(
            relative_change, row["volume"], args.max_relative_error,
            args.max_relative_improvement,
        )
        results.append(
            {
                "sigma": sigma,
                "run": row["run"],
                "published_J": published,
                "verified_J": value,
                "volume": row["volume"],
                "relative_change": relative_change,
                "max_relative_error": args.max_relative_error,
                "max_relative_improvement": args.max_relative_improvement,
                "within_tolerance": within_tolerance,
            }
        )

    output = REPRO / "results" / "figure2-paper-grid.csv"
    with output.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    density_panel(
        "figure2-paper-grid.png",
        "MBB frequency sweep · 300 × 100",
        [
            [(runs[s], rf"$\sigma = {s}$") for s in group]
            for group in ((2, 4, 5), (6, 7, 13))
        ],
        fields,
        metrics,
    )
    for result in results:
        print(
            f"σ {result['sigma']:>2}  J {result['verified_J']:.3f}  "
            f"paper {result['published_J']:.1f}  change {result['relative_change']:+.2%}"
        )
    if not all(row["within_tolerance"] for row in results):
        raise SystemExit(f"Figure 2 numerical acceptance check failed. See {output}")

    checkpoints = reference / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    for run in runs.values():
        trained = REPRO / "artifacts" / "weights" / "ff" / run / f"{run}.pt"
        archived = checkpoints / trained.name
        if not archived.is_file():
            shutil.copyfile(trained, archived)
        elif trained.is_file() and archived.read_bytes() != trained.read_bytes():
            raise SystemExit(f"Archived checkpoint differs from verified run {run}")
    np.savez_compressed(reference / "figure2-fields.npz", **fields)
    shutil.copyfile(output, reference / "figure2-metrics.csv")
    print(
        "Figure 2 numerical acceptance passed. Review figure2-paper-grid.png against the paper."
    )


if __name__ == "__main__":
    main()
