"""Manually retrain one archived paper case in a fresh directory and check it."""

import argparse
import ast
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from .paper_checks import PAPER_OPTIONS, REPRO, accepted, completed_metrics
from .verify_figure2 import PAPER_COMPLIANCE
from .verify_figure4 import ARCHIVED_WIDTH, PAPER_PANELS


ROOT = REPRO.parent
PAPER_CASES = {
    **{f"mbb-300x100-s{sigma}": (300, sigma, j) for sigma, j in PAPER_COMPLIANCE.items()},
    **{f"mbb-{width}x{width // 3}-s{sigma}": (width, sigma, j)
       for row in PAPER_PANELS for width, sigma, j in row if width == ARCHIVED_WIDTH},
}
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "MESHFEM_NUM_THREADS")
STEP_VALUES = re.compile(
    r"Total Steps: (\d+), Resolution Steps: (\d+), "
    r"Compliance loss ([-+\d.eE]+), Training loss ([-+\d.eE]+), Volume ([-+\d.eE]+)"
)


def archived_settings(case):
    archive = REPRO / "runs" / f"{case}.log"
    with archive.open() as stream:
        command = shlex.split(next(stream))
        settings = dict(item.split("=", 1) for item in next(stream).split())
    flags = dict(zip(command[3::2], command[4::2]))
    return int(flags["--cs"]), {name: settings[name] for name in THREAD_VARIABLES}


def training_command(case, checkpoint_count, steps=None):
    width, sigma, _ = PAPER_CASES[case]
    options = dict(PAPER_OPTIONS)
    if steps is not None:
        options["--iter"] = str(steps)
    return [
        sys.executable, "-u", "training/train_xdg.py", "--jid", case, "--device", "cuda",
        "--grid", f"[{width},{width // 3}]", "--sigma", str(sigma),
        "--v0", ".3", "--lr", "1e-5", "--cs", str(checkpoint_count), "--volume-cap", "1500",
        *(item for pair in options.items() for item in pair),
    ]


def compare_prefix(reference_log, replay_log, steps):
    """Compare the logged decimal values, including their recorded precision."""
    expected = [match.groups() for match in STEP_VALUES.finditer(reference_log)][:steps]
    observed = [match.groups() for match in STEP_VALUES.finditer(replay_log)][:steps]
    step_numbers = list(range(1, steps + 1))
    for label, rows in (("archived", expected), ("replayed", observed)):
        if [int(row[0]) for row in rows] != step_numbers:
            raise ValueError(f"The {label} log does not contain consecutive steps 1–{steps}")

    fields = ("step", "resolution_step", "compliance_loss", "training_loss", "volume")
    differences = [
        {"expected": dict(zip(fields, before)), "observed": dict(zip(fields, after))}
        for before, after in zip(expected, observed) if before != after
    ]
    return {
        "steps": steps,
        "initial_expected": dict(zip(fields, expected[0])),
        "initial_observed": dict(zip(fields, observed[0])),
        "matched_steps": steps - len(differences),
        "first_difference": differences[0] if differences else None,
        "passed": not differences,
    }


def check_run(case, output_dir):
    import numpy as np
    from ndr.density_io import read_legacy_density

    from .report import independent_compliances

    width, _, published = PAPER_CASES[case]
    grid = (width, width // 3)
    log = (output_dir / "training.log").read_text()
    final = completed_metrics(log)
    if final is None:
        raise ValueError("The training log has no successful final measurement")
    logged_j, logged_volume = final
    paths = output_dir / "densities" / "ff" / case
    density_path, = paths.glob("*_test)*_pred.npy")
    field = read_legacy_density(density_path)
    if field.shape != grid[::-1] or not np.isfinite(field).all():
        raise ValueError("The final density field has an invalid shape or nonfinite values")
    if field.min() < 0 or field.max() > 1:
        raise ValueError("The final density field lies outside [0, 1]")
    checkpoint = output_dir / "weights" / "ff" / case / f"{case}.pt"
    if not checkpoint.is_file():
        raise ValueError(f"Missing final checkpoint {checkpoint}")

    config = json.loads((ROOT / PAPER_OPTIONS["--prob"]).read_text())
    config["gridDimensions"] = list(grid)
    config["maxVolume"] = [0.3]
    logged_config = re.search(r"^VoxelFEM problem configs: (.*)$", log, re.MULTILINE)
    if logged_config is None or ast.literal_eval(logged_config[1]) != config:
        raise ValueError("The logged FEM problem differs from the paper case")
    volume = float(field.mean(dtype=np.float64))
    np.testing.assert_allclose(volume, logged_volume, atol=2e-7, rtol=0)
    verified_j, _ = independent_compliances(field, config)
    np.testing.assert_allclose(verified_j, logged_j, rtol=2e-6, atol=1e-6)
    change = (verified_j - published) / published
    return {
        "case": case,
        "published_J": published,
        "logged_J": logged_j,
        "verified_J": verified_j,
        "volume": volume,
        "relative_change": change,
        "passed": accepted(change, volume),
        "training_log": "training.log",
        "density": str(density_path.relative_to(output_dir)),
        "checkpoint": str(checkpoint.relative_to(output_dir)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=sorted(PAPER_CASES))
    parser.add_argument("output_dir", type=Path, help="new directory for this replay")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int, default=100, help="initial steps to compare (default: 100)")
    budget.add_argument("--full", action="store_true", help="train to completion and verify final compliance")
    args = parser.parse_args(argv)
    steps = None if args.full else args.steps
    if steps is not None and not 1 <= steps < int(PAPER_OPTIONS["--iter"]):
        parser.error("--steps must be positive and shorter than the full paper run")
    output_dir = args.output_dir.resolve()
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"the output directory already exists: {output_dir}")
    for subdir in ("images/ff", "loss/ff", "densities/ff", "weights/ff"):
        (output_dir / subdir).mkdir(parents=True)

    checkpoint_count, threads = archived_settings(args.case)
    command = training_command(args.case, checkpoint_count, steps)
    env = dict(os.environ, **threads, NDR_LOG_DIR=str(output_dir))
    native = str(ROOT / "VoxelFEM" / "python")
    env["PYTHONPATH"] = os.pathsep.join(part for part in (native, env.get("PYTHONPATH")) if part)
    log_path = output_dir / "training.log"
    print(f"Training {args.case}. Watch progress in {log_path}", flush=True)
    with log_path.open("w") as log:
        log.write("Command " + " ".join(map(shlex.quote, command)) + "\n")
        log.write(" ".join(f"{key}={value}" for key, value in threads.items()) + "\n")
        log.flush()
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        log.write(f"\nExit status: {result.returncode}\n")
    if result.returncode:
        raise SystemExit(f"Training failed with status {result.returncode}. See {log_path}")

    if steps is None:
        # Apply the archived thread configuration before importing the verification stack.
        os.environ.update(threads)
        report = check_run(args.case, output_dir)
    else:
        archive = REPRO / "runs" / f"{args.case}.log"
        report = {
            "case": args.case,
            "training_log": log_path.name,
            "baseline_log": str(archive.relative_to(ROOT)),
            **compare_prefix(archive.read_text(), log_path.read_text(), steps),
        }
    report_path = output_dir / "result.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    verdict = "passed" if report["passed"] else "failed"
    print(f"{args.case} {verdict}. Report saved to {report_path}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
