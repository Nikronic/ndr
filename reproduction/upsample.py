"""Evaluate MBB upsampling by the compliance change during voxel OC."""

import argparse
import csv
import json
import multiprocessing
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import utils
import pyVoxelFEM
from ipopt_helpers import initializeTensorProductSimulator
from networks import MLP

ARTIFACTS = ROOT / "reproduction" / "artifacts"
RESULTS = ROOT / "reproduction" / "results"


def source_density(run_id):
    directory = ARTIFACTS / "densities" / "ff" / run_id
    candidates = list(directory.glob("*_test)*_pred.npy"))
    if len(candidates) != 1:
        raise ValueError(
            f"{run_id} has {len(candidates)} final density exports in {directory}"
        )
    # Training exports negative densities in image order (y, x).
    return -np.load(candidates[0], allow_pickle=False).astype(np.float64)


def sample_neural_field(run_id, grid, checkpoint=None):
    if checkpoint is None:
        checkpoint = ARTIFACTS / "weights" / "ff" / run_id / f"{run_id}.pt"
    weights = torch.load(str(checkpoint), map_location="cpu")
    model = MLP(
        in_features=2,
        n_neurons=256,
        n_layers=4,
        embedding_size=1024,
        scale=weights["scale"],
        output_act=torch.nn.Sigmoid(),
    )
    model.load_state_dict(weights["model_state_dict"])
    model.B = weights["B"]
    model.eval()
    with torch.no_grad():
        coords = utils.get_mgrid(grid, utils.cell_center_domain(grid))
        return model(coords).reshape(grid).T.numpy().astype(np.float64)


def ready_jobs(jobs):
    remaining = list(jobs)
    while remaining:
        ready = set()
        for prefix, sigma in {(job[0], job[1]) for job in remaining}:
            log = ROOT / "reproduction" / "runs" / f"{prefix}{sigma}.log"
            if log.is_file():
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size - 4096))
                    completed = re.search(rb"Exit status: (\d+)", stream.read())
                if completed:
                    if completed[1] != b"0":
                        raise RuntimeError(f"Source run failed. See {log}")
                    ready.add((prefix, sigma))
        for job in remaining:
            if (job[0], job[1]) in ready:
                yield job
        remaining = [job for job in remaining if (job[0], job[1]) not in ready]
        if remaining:
            time.sleep(5)


def evaluate(job):
    source_prefix, sigma, height, max_steps, method, resume = job
    config = json.loads((ROOT / "problems/2d/mbb_beam.json").read_text())
    volume = config["maxVolume"][0]
    grid = (3 * height, height)
    run_id = f"{source_prefix}{sigma}"
    started = time.perf_counter()
    coarse = source_density(run_id)
    if method == "bicubic":
        image = torch.from_numpy(coarse)[None, None]
        upsampled = torch.nn.functional.interpolate(
            image,
            size=grid[::-1],
            mode="bicubic",
            align_corners=False,
        )[0, 0].numpy()
    else:
        upsampled = sample_neural_field(run_id, grid)
    clipped_fraction = np.mean((upsampled < 0) | (upsampled > 1))
    initial = np.clip(upsampled, 0, 1).T.flatten()
    print(
        f"{run_id} -> {grid[0]}x{grid[1]} ({method}) starting OC",
        file=sys.stderr,
        flush=True,
    )

    simulator = initializeTensorProductSimulator(
        config["orderFEM"],
        config["domainCorners"],
        grid,
        volume,
        config["E0"],
        config["Emin"],
        config["SIMPExponent"],
        str(ROOT / config["MATERIAL_PATH"]),
        str(ROOT / config["BC_PATH"]),
    )
    objective = pyVoxelFEM.ComplianceObjective(simulator)
    constraint = pyVoxelFEM.TotalVolumeConstraint(volume)
    raw = pyVoxelFEM.TopologyOptimizationProblem(simulator, objective, [constraint], [])
    raw.setVars(initial)
    raw_compliance = 2 * raw.evaluateObjective()

    filters = [pyVoxelFEM.SmoothingFilter(), pyVoxelFEM.ProjectionFilter()]
    problem = pyVoxelFEM.TopologyOptimizationProblem(
        simulator, objective, [constraint], filters
    )
    problem.setVars(initial)
    start_compliance = 2 * problem.evaluateObjective()
    start_density = simulator.getDensities()
    comparison_dir = ARTIFACTS / "upsampling"
    if method == "bicubic":
        comparison_dir /= "bicubic"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{run_id}-to-{grid[0]}x{grid[1]}"
    checkpoint = comparison_dir / f"{stem}.oc-progress.npz"
    step = 0
    mean_squared_change = float("inf")
    previous_elapsed = 0.0
    if resume and checkpoint.is_file():
        with np.load(checkpoint, allow_pickle=False) as saved:
            step = int(saved["step"])
            mean_squared_change = float(saved["mean_squared_change"])
            previous_elapsed = float(saved["elapsed_seconds"])
            problem.setVars(saved["variables"])
        print(f"{stem} continuing after voxel step {step}", file=sys.stderr, flush=True)

    optimizer = pyVoxelFEM.OCOptimizer(problem)
    previous_vars = problem.getVars()
    for step in range(step + 1, max_steps + 1):
        optimizer.step()
        current_vars = problem.getVars()
        mean_squared_change = np.mean(np.square(current_vars - previous_vars))
        if mean_squared_change <= 1e-7:
            break
        if step % 50 == 0:
            temporary = checkpoint.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez(
                    stream,
                    step=step,
                    mean_squared_change=mean_squared_change,
                    variables=current_vars,
                    elapsed_seconds=previous_elapsed + time.perf_counter() - started,
                )
            temporary.replace(checkpoint)
        previous_vars = current_vars

    final = simulator.getDensities()
    final_compliance = 2 * problem.evaluateObjective()
    np.savez_compressed(
        comparison_dir / f"{stem}.npz",
        initial=initial.reshape(grid).T,
        oc_start=start_density.reshape(grid).T,
        final=final.reshape(grid).T,
    )
    if checkpoint.is_file():
        checkpoint.unlink()

    return {
        "source_run": run_id,
        "method": method,
        "sigma": sigma,
        "source_nx": coarse.shape[1],
        "source_ny": coarse.shape[0],
        "nx": grid[0],
        "ny": grid[1],
        "oc_start_compliance": start_compliance,
        "oc_final_compliance": final_compliance,
        "oc_compliance_reduction": start_compliance - final_compliance,
        "oc_start_volume": start_density.mean(),
        "oc_final_volume": final.mean(),
        "raw_upsampled_compliance": raw_compliance,
        "raw_upsampled_volume": initial.mean(),
        "raw_to_final_compliance_reduction": raw_compliance - final_compliance,
        "filter_compliance_change": start_compliance - raw_compliance,
        "source_volume": coarse.mean(),
        "clipped_fraction": clipped_fraction,
        "oc_steps": step,
        "mean_squared_change": mean_squared_change,
        "converged": mean_squared_change <= 1e-7,
        "elapsed_seconds": previous_elapsed + time.perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["neural", "bicubic"], default="neural")
    parser.add_argument(
        "--paper-grids",
        action="store_true",
        help="Use the 300×100 source and Figure 5 target grids",
    )
    parser.add_argument("--source-prefix")
    parser.add_argument("--scales", type=int, nargs="+", default=[2, 4, 6, 7, 9])
    parser.add_argument("--heights", type=int, nargs="+")
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--wait-for-sources",
        action="store_true",
        help="Start each group when its ENDR training log records success",
    )
    parser.add_argument(
        "--resume-output",
        action="store_true",
        help="Append cases missing from an existing output CSV",
    )
    args = parser.parse_args()
    source_prefix = args.source_prefix or (
        "mbb-300x100-s" if args.paper_grids else "mbb-90x30-s"
    )
    default_heights = (
        list(range(100, 301, 25))
        if args.paper_grids
        else [30, 38, 45, 53, 60, 68, 75, 83, 90]
    )
    heights = args.heights or default_heights
    if min(*heights, args.max_steps, args.workers) <= 0:
        parser.error("heights, max steps, and workers must be positive")
    if args.output is None:
        grid_label = "paper-grids" if args.paper_grids else "reduced"
        args.output = RESULTS / f"figure5-{args.method}-{grid_label}.csv"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_exists = args.output.is_file()
    existing_rows = []
    if args.resume_output and output_exists:
        with args.output.open() as stream:
            existing_rows = list(csv.DictReader(stream))
        if any(row.get("converged") not in {"True", "False"} for row in existing_rows):
            raise ValueError(f"{args.output} contains an incomplete row")
    completed = {
        (row["source_run"], row["method"], int(row["ny"])) for row in existing_rows
    }
    jobs = [
        (source_prefix, sigma, height, args.max_steps, args.method, args.resume_output)
        for sigma in args.scales
        for height in sorted(heights, reverse=True)
        if (f"{source_prefix}{sigma}", args.method, height) not in completed
    ]
    if args.wait_for_sources:
        jobs = ready_jobs(jobs)
    context = multiprocessing.get_context("spawn")
    with args.output.open("a" if args.resume_output else "x") as stream, context.Pool(
        args.workers
    ) as pool:
        writer = (
            csv.DictWriter(stream, fieldnames=existing_rows[0].keys())
            if existing_rows
            else None
        )
        for result in pool.imap_unordered(evaluate, jobs):
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=result.keys())
                writer.writeheader()
            writer.writerow(result)
            stream.flush()
            print(
                f"{result['source_run']} -> {result['nx']}x{result['ny']} "
                f"voxel J reduction {result['oc_compliance_reduction']:.5f} "
                f"after {result['oc_steps']} OC steps",
                file=sys.stderr,
                flush=True,
            )


if __name__ == "__main__":
    main()
