"""Verify saved 2D fields with a fresh solve and render the reduced experiments."""

import ast
import csv
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import utils
import pyVoxelFEM
from ipopt_helpers import initializeTensorProductSimulator

REPRO = ROOT / "reproduction"
RESULTS = REPRO / "results"
NUMBER = r"([-+0-9.eE]+)"
FINAL = re.compile(
    rf"Final step, Compliance loss {NUMBER}, Binary Compliance loss {NUMBER}, Volume {NUMBER}"
)


def checkerboard_fraction(binary):
    a = binary[:-1, :-1]
    b = binary[:-1, 1:]
    c = binary[1:, :-1]
    d = binary[1:, 1:]
    return np.mean((a == d) & (b == c) & (a != b))


def independent_compliances(field, config):
    grid = tuple(config["gridDimensions"])
    volume = config["maxVolume"][0]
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
    problem = pyVoxelFEM.TopologyOptimizationProblem(simulator, objective, [], [])
    problem.setVars(field.T.flatten().astype(np.float64))
    continuous = 2 * problem.evaluateObjective()
    problem.setVars((field.T.flatten() > 0.5).astype(np.float64))
    binary = 2 * problem.evaluateObjective()
    return continuous, binary


def collect(run_ids=None, saved_fields=None):
    rows = []
    fields = {}
    for log in sorted((REPRO / "runs").glob("*.log")):
        if run_ids is not None and log.stem not in run_ids:
            continue
        contents = log.read_text(errors="replace")
        final = FINAL.search(contents)
        if final is None or "Exit status: 0" not in contents:
            continue
        method = "ENDR" if "training/train_xdg.py" in contents else "OC"
        line = re.search(r"^VoxelFEM problem configs: (.*)$", contents, re.MULTILINE)
        config = ast.literal_eval(line.group(1))
        grid = tuple(config["gridDimensions"])
        compliance, binary_logged, volume = map(float, final.groups())
        runtime = re.findall(r"Overall runtime: " + NUMBER, contents)
        peak_cuda = re.search(r"CUDA peak allocated " + NUMBER, contents)
        row = {
            "run": log.stem,
            "method": method,
            "problem": config["problem_name"],
            "grid": "x".join(map(str, grid)),
            "device": "cuda" if "--device cuda" in contents else "cpu",
            "target_volume": config["maxVolume"][0],
            "volume": volume,
            "logged_compliance": compliance,
            "logged_binary_compliance": binary_logged,
            "verified_compliance": "",
            "verified_binary_compliance": "",
            "binary_volume": "",
            "gray_fraction": "",
            "alternating_2x2_fraction": "",
            "runtime_seconds": float(runtime[-1]) if runtime else "",
            "peak_cuda_allocated_mib": float(peak_cuda.group(1)) if peak_cuda else "",
        }
        if len(grid) == 2:
            outputs = (
                REPRO
                / "artifacts"
                / "densities"
                / ("ff" if method == "ENDR" else "gt")
                / log.stem
            )
            pattern = "*_test)*_pred.npy" if method == "ENDR" else "*_gt.npy"
            candidates = [p for p in outputs.glob(pattern) if "_iter" not in p.name]
            if not candidates and saved_fields is not None and log.stem in saved_fields:
                field = saved_fields[log.stem]
            elif len(candidates) == 1:
                field = -np.load(candidates[0])
            else:
                raise ValueError(
                    f"{log.stem} has {len(candidates)} final density files"
                )
            assert field.shape == grid[::-1] and np.isfinite(field).all()
            assert field.min() >= -1e-12 and field.max() <= 1 + 1e-12
            continuous, binary = independent_compliances(field, config)
            np.testing.assert_allclose(continuous, compliance, rtol=2e-6, atol=1e-6)
            np.testing.assert_allclose(field.mean(), volume, atol=2e-7)
            if method == "ENDR":
                np.testing.assert_allclose(binary, binary_logged, rtol=2e-6, atol=1e-6)
            row.update(
                verified_compliance=continuous,
                verified_binary_compliance=binary,
                binary_volume=np.mean(field > 0.5),
                gray_fraction=np.mean((field > 0.1) & (field < 0.9)),
                alternating_2x2_fraction=checkerboard_fraction(field > 0.5),
            )
            fields[log.stem] = field
        rows.append(row)
    return rows, fields


def density_panel(filename, title, matrix, fields, metrics):
    fig, panels = plt.subplots(
        len(matrix),
        len(matrix[0]),
        squeeze=False,
        figsize=(3 * len(matrix[0]), 2.25 * len(matrix) + 0.4),
    )
    for axes_row, entries in zip(panels, matrix):
        for ax, (run_id, label) in zip(axes_row, entries):
            ax.set_axis_off()
            if run_id in fields:
                row = metrics[run_id]
                ax.imshow(
                    fields[run_id], cmap="gray_r", vmin=0, vmax=1, interpolation="none"
                )
                ax.set_title(
                    f"{label}\nJ = {row['verified_compliance']:.3f}   V = {row['volume']:.4f}",
                    fontsize=10,
                )
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(RESULTS / filename, dpi=175)
    plt.close(fig)


def plot_upsampling(method="ENDR"):
    method_slug = {"ENDR": "neural", "bicubic": "bicubic"}[method]
    result_path = RESULTS / f"figure5-{method_slug}-paper-grids.csv"
    if not result_path.is_file():
        return
    with result_path.open() as stream:
        rows = list(csv.DictReader(stream))
    scales = sorted({int(row["sigma"]) for row in rows})
    widths = sorted({int(row["nx"]) for row in rows})
    metric = "oc_compliance_reduction"
    by_grid = []
    for width in widths:
        # A run at its step cap is still plotted but has no converged ranking.
        eligible = [
            row
            for row in rows
            if int(row["nx"]) == width and row["converged"] == "True"
        ]
        if eligible:
            by_grid.append(min(eligible, key=lambda row: abs(float(row[metric]))))
    by_scale = []
    for scale in scales:
        eligible = [
            row
            for row in rows
            if int(row["sigma"]) == scale and row["converged"] == "True"
        ]
        if eligible:
            best = dict(min(eligible, key=lambda row: abs(float(row[metric]))))
            finer = [row for row in eligible if int(row["nx"]) > int(row["source_nx"])]
            if finer:
                fine_best = min(finer, key=lambda row: abs(float(row[metric])))
                raw_best = min(
                    finer,
                    key=lambda row: abs(
                        float(row["raw_to_final_compliance_reduction"])
                    ),
                )
                best.update(
                    fine_nx=fine_best["nx"],
                    fine_ny=fine_best["ny"],
                    fine_oc_compliance_reduction=fine_best[metric],
                    raw_best_fine_nx=raw_best["nx"],
                    raw_best_fine_ny=raw_best["ny"],
                    raw_best_fine_absolute_change=abs(
                        float(raw_best["raw_to_final_compliance_reduction"])
                    ),
                )
            by_scale.append(best)
    columns = [
        "nx",
        "ny",
        "sigma",
        "oc_start_compliance",
        "oc_final_compliance",
        metric,
    ]
    scale_columns = columns + [
        "fine_nx",
        "fine_ny",
        "fine_oc_compliance_reduction",
        "raw_best_fine_nx",
        "raw_best_fine_ny",
        "raw_best_fine_absolute_change",
    ]
    for suffix, best_cases, fields in (
        ("grid", by_grid, columns),
        ("sigma", by_scale, scale_columns),
    ):
        with (RESULTS / f"figure5-{method_slug}-best-by-{suffix}.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(best_cases)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, value, title, caption in (
        (
            axes[0],
            lambda row: float(row[metric]),
            "From the initial voxel objective",
            r"$J_{\mathrm{diff}}$",
        ),
        (
            axes[1],
            lambda row: abs(float(row["raw_to_final_compliance_reduction"])),
            "From the raw ENDR field" if method == "ENDR" else "From the raw interpolated field",
            r"$|J_{\mathrm{diff}}|$",
        ),
    ):
        for scale in scales:
            series = sorted(
                (row for row in rows if int(row["sigma"]) == scale),
                key=lambda row: int(row["nx"]),
            )
            (line,) = ax.plot(
                [int(row["nx"]) for row in series],
                [value(row) for row in series],
                marker="o",
                markersize=4,
                label=rf"$\sigma = {scale}$",
            )
            if ax is axes[1]:
                converged = [
                    row
                    for row in series
                    if row["converged"] == "True"
                    and int(row["nx"]) > int(row["source_nx"])
                ]
                if converged:
                    best = min(converged, key=value)
                    ax.scatter(
                        int(best["nx"]),
                        value(best),
                        color=line.get_color(),
                        marker="D",
                        s=38,
                        zorder=5,
                    )
        if ax is axes[0] and by_grid:
            ax.scatter(
                [int(row["nx"]) for row in by_grid],
                [value(row) for row in by_grid],
                marker="*",
                s=105,
                color="white",
                edgecolor="black",
                linewidths=0.9,
                zorder=5,
                label=r"Best $\sigma$ at each $\mathrm{grid}_t$",
            )
        capped = [row for row in rows if row["converged"] != "True"]
        if capped:
            ax.scatter(
                [int(row["nx"]) for row in capped],
                [value(row) for row in capped],
                marker="x",
                s=65,
                color="black",
                zorder=6,
                label="Reached step cap",
            )
        ax.set(
            xlabel=r"$\mathrm{grid}_t$ (longest axis)",
            ylabel=caption,
            title=title,
            xticks=widths,
        )
        ax.axhline(0, color="0.5", linewidth=0.7)
        ax.grid(axis="y", alpha=0.2)
        ax.legend()
    fig.suptitle(
        f"MBB {method} upsampling from " + r"$\mathrm{grid}_s = 300 \times 100$",
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(RESULTS / f"figure5-{method_slug}-paper-grids.png", dpi=175)
    plt.close(fig)


def make_plots(fields, metrics):
    density_panel(
        "figure2.png",
        "MBB frequency sweep · 90 × 30",
        [
            [(f"mbb-90x30-s{s}", f"σ = {s}") for s in row]
            for row in ([2, 4, 5], [6, 7, 13])
        ],
        fields,
        metrics,
    )
    density_panel(
        "figure3.png",
        "MBB frequency and voxel smoothing",
        [
            [(f"mbb-90x30-s{s}", f"σ = {s} · 90 × 30") for s in [2, 4, 6, 7, 13]],
            [(f"mbb-120x40-r{r}", f"Radius {r} · 120 × 40") for r in [4, 3, 2, 1, 0]],
            [
                (f"mbb-{n}x{n // 3}-r1", f"Radius 1 · {n} × {n // 3}")
                for n in [30, 60, 90, 120, 150]
            ],
        ],
        fields,
        metrics,
    )
    density_panel(
        "figure4.png",
        "MBB trained independently across meshes",
        [
            [
                (f"mbb-{n}x{n // 3}-s{s}", f"σ = {s} · {n} × {n // 3}")
                for n in [90, 120, 150]
            ]
            for s in [6, 2]
        ],
        fields,
        metrics,
    )
    density_panel(
        "figure6.png",
        "Reduced 2D benchmarks",
        [
            [("mbb-90x30-s6", "MBB · ENDR, σ = 6"), ("mbb-90x30-r1", "MBB · Voxel OC")],
            [
                ("roof-36x36-s4-paper-cap", "Roof · ENDR, σ = 4"),
                ("roof-36x36-r1", "Roof · Voxel OC"),
            ],
            [
                ("bridge-60x30-s4-paper-cap", "Bridge · ENDR, σ = 4"),
                ("bridge-60x30-r1", "Bridge · Voxel OC"),
            ],
        ],
        fields,
        metrics,
    )

    fig5 = RESULTS / "figure5.csv"
    if fig5.is_file():
        with fig5.open() as stream:
            rows = list(csv.DictReader(stream))
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for ax, metric, title in zip(
            axes,
            ["filtered_compliance_reduction", "compliance_reduction"],
            ["From the initial voxel objective", "From the raw neural field"],
        ):
            for sigma in sorted({int(row["sigma"]) for row in rows}):
                points = [row for row in rows if int(row["sigma"]) == sigma]
                ax.plot(
                    [int(row["nx"]) for row in points],
                    [float(row[metric]) for row in points],
                    marker="o",
                    markersize=4,
                    label=rf"$\sigma = {sigma}$",
                )
            ax.axhline(0, color="0.5", linewidth=0.7)
            ax.set(
                xlabel=r"$\mathrm{grid}_t$ (longest axis)",
                ylabel=r"$J_{\mathrm{diff}}$",
                title=title,
            )
            ax.set_yscale("symlog", linthresh=20)
            ax.grid(axis="y", alpha=0.2)
            ax.legend()
        fig.suptitle(
            r"MBB neural upsampling from $\mathrm{grid}_s = 90 \times 30$",
            fontweight="bold",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(RESULTS / "figure5.png", dpi=175)
        plt.close(fig)

    plot_upsampling(method="ENDR")

    figure10 = {}
    figure10_metrics = {}
    for path in RESULTS.glob("fig10-mbb-*.npz"):
        with np.load(path) as data:
            figure10[path.stem] = data["density"]
            figure10_metrics[path.stem] = {
                "verified_compliance": float(data["compliance"]),
                "volume": data["density"].mean(),
            }
    if figure10:
        density_panel(
            "figure10.png",
            "MBB density-space OC · 90 × 30",
            [
                [
                    (f"fig10-mbb-90x30-s{s}-mse{n}", f"σ = {s} · {n} MSE steps")
                    for s, n in row
                ]
                for row in ([(2, 50), (13, 50)], [(7, 50), (13, 4)])
            ],
            figure10,
            figure10_metrics,
        )


def mesh_comparison(fields, metrics):
    with (RESULTS / "figure4.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "sigma",
                "grid",
                "verified_compliance",
                "binary_iou_to_150x50",
                "density_mae_to_150x50",
            ]
        )
        for sigma in [2, 6]:
            reference = fields.get(f"mbb-150x50-s{sigma}")
            if reference is None:
                continue
            for width in [90, 120, 150]:
                run_id = f"mbb-{width}x{width // 3}-s{sigma}"
                field = fields[run_id]
                iy = ((np.arange(50) + 0.5) * field.shape[0] / 50).astype(int)
                ix = ((np.arange(150) + 0.5) * field.shape[1] / 150).astype(int)
                field = field[np.ix_(iy, ix)]
                mask, reference_mask = field > 0.5, reference > 0.5
                iou = np.count_nonzero(mask & reference_mask) / np.count_nonzero(
                    mask | reference_mask
                )
                writer.writerow(
                    [
                        sigma,
                        metrics[run_id]["grid"],
                        metrics[run_id]["verified_compliance"],
                        iou,
                        np.mean(np.abs(field - reference)),
                    ]
                )


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows, fields = collect()
    if not rows:
        raise RuntimeError("No complete reproduction runs found")
    with (RESULTS / "runs.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(RESULTS / "densities.npz", **fields)
    metrics = {row["run"]: row for row in rows}
    mesh_comparison(fields, metrics)
    make_plots(fields, metrics)
    print(f"Recorded {len(rows)} runs and verified {len(fields)} 2D density fields.")


if __name__ == "__main__":
    main()
