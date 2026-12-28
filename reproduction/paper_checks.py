"""Check and archive the published MBB frequency and mesh comparisons."""

import argparse
import csv
import math
import re
import shutil
import sys
from pathlib import Path

if __package__:
    from .run_logs import parse_command
else:
    from run_logs import parse_command

REPRO = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(REPRO.parent))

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


FINAL_LOG = re.compile(
    r"^Final step, Compliance loss ([-+0-9.eE]+), Binary Compliance loss [-+0-9.eE]+, "
    r"Volume ([-+0-9.eE]+)$", re.MULTILINE,
)


def completed_metrics(text):
    final = FINAL_LOG.search(text)
    if final is None or "Exit status: 0" not in text or "Command terminated by signal" in text:
        return None
    return tuple(map(float, final.groups()))


def read_run_logs(runs):
    logged = {}
    missing = []
    for (width, sigma), run in runs.items():
        log = REPRO / "runs" / f"{run}.log"
        if not log.is_file():
            missing.append(run)
            continue
        text = log.read_text()
        final = completed_metrics(text)
        if final is None:
            missing.append(run)
            continue
        entry, options = parse_command(text.splitlines()[0])
        if (
            entry != "train"
            or options.get("--jid") != run
            or any(options.get(key) != value for key, value in PAPER_OPTIONS.items())
            or options.get("--grid") != f"[{width},{width // 3}]"
            or float(options.get("--sigma", "nan")) != sigma
            or float(options.get("--v0", "nan")) != 0.3
            or float(options.get("--lr", "nan")) != 1e-5
            or float(options.get("--volume-cap", "nan")) != 1500
            or "--checkpoint" in options
        ):
            raise SystemExit(f"Run {run} did not use the documented comparison settings")
        logged[run] = final
    if missing:
        raise SystemExit(
            f"Missing successful runs: {', '.join(missing)}. "
            "See reproduction/README.md for the manual replay."
        )
    return logged


def load_logged_fields(runs, logged, saved):
    import numpy as np

    from ndr.io.density import read_legacy_density

    fields = {}
    metrics = {}
    for (width, sigma), run in runs.items():
        directory = REPRO / "artifacts/densities/ff" / run
        candidates = list(directory.glob("*_test)*_pred.npy"))
        if len(candidates) == 1:
            field = read_legacy_density(candidates[0])
        elif not candidates and saved.is_file():
            with np.load(saved, allow_pickle=False) as archive:
                field = archive[run]
        else:
            raise ValueError(f"{run} has {len(candidates)} final density exports")
        height = width // 3
        if field.shape != (height, width) or not np.isfinite(field).all():
            raise ValueError(f"Invalid density field for {run}")
        if field.min() < 0 or field.max() > 1:
            raise ValueError(f"Density lies outside [0, 1] for {run}")
        compliance, volume = logged[run]
        np.testing.assert_allclose(field.mean(dtype=np.float64), volume, atol=2e-7, rtol=0)
        fields[run] = field
        metrics[run] = {
            "run": run, "method": "ENDR", "grid": f"{width}x{height}",
            "volume": volume, "logged_compliance": compliance,
        }
    return metrics, fields


def verify(figure, title, groups):

    """Check independent MBB training runs against a published panel layout."""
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
    if figure == 4:
        parser.add_argument("--width", type=int, choices=(450, 600, 750))
        parser.add_argument("--logged-only", action="store_true",
                            help="Archive the completed width from saved files without a new FEM solve")
    args = parser.parse_args()
    width_subset = getattr(args, "width", None)
    logged_only = getattr(args, "logged_only", False)
    if logged_only and width_subset is None:
        parser.error("--logged-only requires --width")
    if width_subset is not None:
        groups = [tuple(case for group in groups for case in group if case[0] == width_subset)]
        title += f" · {width_subset} × {width_subset // 3}"

    for name in ("max_relative_error", "max_relative_improvement"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")

    cases = [case for group in groups for case in group]
    runs = {
        (width, sigma): f"mbb-{width}x{width // 3}-s{sigma}"
        for width, sigma, _ in cases
    }
    logged = read_run_logs(runs)
    import numpy as np
    if __package__:
        from .density_plots import density_panel
    else:
        from density_plots import density_panel

    reference = REPRO / "reference"
    stem = f"figure{figure}"
    if width_subset is not None:
        stem += f"-{width_subset}x{width_subset // 3}"
    if logged_only:
        stem += "-logged"
    saved = reference / f"{stem}-fields.npz"
    compliance_key = "logged_compliance" if logged_only else "verified_compliance"
    value_key = "logged_J" if logged_only else "verified_J"
    if logged_only:
        metrics, fields = load_logged_fields(runs, logged, saved)
    else:
        if __package__:
            from .report import collect
        else:
            from report import collect

        available = {}
        archives = sorted(reference.glob(f"figure{figure}-*-logged-fields.npz"))
        for archive in [*archives, saved]:
            if archive.is_file():
                with np.load(archive, allow_pickle=False) as data:
                    available.update({run: data[run] for run in runs.values() if run in data})
        rows, fields = collect(set(runs.values()), saved_fields=available)
        metrics = {row["run"]: row for row in rows}
    results = []
    for width, sigma, published in cases:
        run = runs[width, sigma]
        row = metrics[run]
        if row["grid"] != f"{width}x{width // 3}" or row["method"] != "ENDR":
            raise ValueError(f"{run} must be a {width} × {width // 3} ENDR run")
        value = row[compliance_key]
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
                value_key: value,
                "volume": row["volume"],
                "relative_change": relative_change,
                "max_relative_error": args.max_relative_error,
                "max_relative_improvement": args.max_relative_improvement,
                "within_tolerance": within_tolerance,
            }
        )
        if figure == 4:
            results[-1]["grid"] = row["grid"]

    output = REPRO / "results" / f"{stem}-paper-grid.csv"
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    density_panel(
        f"{stem}-paper-grid.png",
        title,
        [
            [
                (runs[width, sigma], rf"$\sigma = {sigma}$" if figure == 2 or width_subset else
                 f"{width} × {width // 3}\n" + rf"$\sigma = {sigma}$")
                for width, sigma, _ in group
            ]
            for group in groups
        ],
        fields,
        metrics,
        compliance_key=compliance_key,
    )
    for result in results:
        print(
            f"{result['run']}  J {result[value_key]:.3f}  "
            f"paper {result['published_J']:.1f}  change {result['relative_change']:+.2%}"
        )
    if not all(row["within_tolerance"] for row in results):
        raise SystemExit(f"Figure {figure} numerical acceptance check failed. See {output}")

    checkpoints = reference / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    for run in runs.values():
        trained = REPRO / "artifacts" / "weights" / "ff" / run / f"{run}.pt"
        archived = checkpoints / trained.name
        if not archived.is_file():
            shutil.copyfile(trained, archived)
        elif trained.is_file() and archived.read_bytes() != trained.read_bytes():
            raise SystemExit(f"Archived checkpoint differs from verified run {run}")
    np.savez_compressed(saved, **fields)
    shutil.copyfile(output, reference / f"{stem}-metrics.csv")
    print(
        f"Figure {figure} {'logged' if logged_only else 'independent FEM'} checks passed. "
        f"Review {stem}-paper-grid.png against the paper."
    )
