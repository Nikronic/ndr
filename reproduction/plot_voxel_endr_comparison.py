"""Archive the observed MBB comparison from saved logs and Figure 5 results."""

import csv
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SOURCE = "mbb-300x100-s13"
BASELINE = "mbb-900x300-uniform-to-endr13"


def resources(log):
    elapsed = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)", log)
    rss = re.search(r"Maximum resident set size \(kbytes\): (\d+)", log)
    seconds = sum(float(part) * 60 ** i for i, part in enumerate(
        reversed(elapsed[1].split(":"))))
    return seconds, int(rss[1]) / 1024 ** 2


def main():
    training = (ROOT / "runs" / f"{SOURCE}.log").read_text()
    inference = (ROOT / "setup/endr13-900x300-inference-time.log").read_text()
    baseline = (ROOT / "runs" / f"{BASELINE}.log").read_text()
    if "Command terminated by signal 15" not in baseline:
        raise ValueError("This comparison expects the archived, manually stopped voxel log")
    trace = [(int(step), float(j)) for step, j in re.findall(
        r"^Total Steps: (\d+), Runtime: [\d.]+, Compliance loss ([\d.]+)",
        baseline, re.MULTILINE)]
    last_step, last_j = trace[-1]
    best_j = min(j for _, j in trace)
    with (RESULTS / "figure5-neural-paper-grids.csv").open(newline="") as stream:
        transfer, = [
            row for row in csv.DictReader(stream)
            if (row["source_run"], row["method"], row["nx"], row["ny"])
            == (SOURCE, "neural", "900", "300")
        ]
    neural_j = float(transfer["raw_upsampled_compliance"])
    volume = float(transfer["raw_upsampled_volume"])
    train_seconds, train_rss = resources(training)
    sample_seconds, sample_rss = resources(inference)
    voxel_seconds, voxel_rss = resources(baseline)
    neural_seconds = train_seconds + sample_seconds
    gpu_mib = float(re.search(r"CUDA peak allocated ([\d.]+) MiB", training)[1])

    with (RESULTS / "voxel-vs-endr-900x300.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([
            "method", "source_grid", "output_grid", "sigma", "status", "oc_steps",
            "compliance", "best_logged_compliance", "output_volume", "volume_budget",
            "wall_seconds", "training_wall_seconds", "sampling_wall_seconds", "peak_host_gib",
            "training_host_gib", "sampling_host_gib", "pytorch_peak_gpu_mib",
        ])
        writer.writerow([
            "ENDR", "300x100", "900x300", 13, "sampled", 0, neural_j, "", volume, 0.30,
            round(neural_seconds, 2), train_seconds, sample_seconds, max(train_rss, sample_rss),
            train_rss, sample_rss, gpu_mib,
        ])
        writer.writerow([
            "Voxel OC", "900x300", "900x300", "", "stopped_before_target", last_step,
            last_j, best_j, "", 0.30, voxel_seconds, "", "", voxel_rss, "", "", "",
        ])

    blue, orange, ink = "#1557a8", "#a54b18", "#1a2433"
    fig, (ax, bars) = plt.subplots(
        1, 2, figsize=(11.4, 5.2), gridspec_kw={"width_ratios": [1.35, 1]}
    )
    fig.subplots_adjust(left=.085, right=.965, bottom=.24, top=.79, wspace=.28)
    fig.text(.085, .94, "Coarse ENDR reaches lower compliance on the fine grid",
             fontsize=18, weight="bold", color=ink)
    fig.text(.085, .88, "MBB beam  •  Evaluated on 900 × 300  •  Volume budget 0.30",
             fontsize=11, color="#475569")

    steps, compliance = zip(*trace)
    ax.plot(steps, compliance, color=orange, lw=2.2)
    ax.scatter([last_step], [last_j], color=orange, s=24, zorder=3)
    ax.annotate(f"Voxel OC stopped\n$J$ = {last_j:.1f}", (last_step, last_j),
                xytext=(-10, 12), textcoords="offset points", ha="right", color=orange)
    ax.axhline(neural_j, color=blue, linestyle="--", lw=1.8)
    ax.text(last_step - 28, neural_j + 4, f"ENDR $J$ = {neural_j:.1f}",
            color=blue, ha="right")
    ax.set(title="Compliance on the fine mesh", xlabel="Voxel OC steps",
           ylabel="Compliance $J$  (lower is better)", xlim=(0, last_step * 1.035),
           ylim=(275, 405))
    ax.xaxis.set_major_locator(MultipleLocator(500))
    ax.yaxis.set_major_locator(MultipleLocator(25))

    def clock(seconds):
        minutes, remainder = divmod(round(seconds), 60)
        return f"{minutes}m {remainder:02d}s"

    bars.barh([1, 0], [neural_seconds / 60, voxel_seconds / 60],
              color=[blue, orange], height=.34)
    bars.set(title="Observed wall time", xlabel="Minutes",
             xlim=(0, voxel_seconds / 60 + 10), ylim=(-.55, 1.55))
    bars.set_yticks([])
    bars.xaxis.set_major_locator(MultipleLocator(10))
    for y, seconds, label, color in (
        (1, neural_seconds, "ENDR training + sampling", blue),
        (0, voxel_seconds, "Voxel OC until stopped", orange),
    ):
        bars.text(0, y + .25, label, color=color, fontsize=11)
        bars.text(seconds / 60 + 1, y, clock(seconds), color=color, va="center",
                  fontsize=10, weight="bold")
    for panel in (ax, bars):
        panel.spines["top"].set_visible(False)
        panel.spines["right"].set_visible(False)
        panel.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e8f0")
    bars.grid(axis="x", color="#e2e8f0")
    fig.text(.085, .091,
             f"ENDR used {1 - neural_seconds / voxel_seconds:.0%} less wall time and yielded "
             f"{(last_j - neural_j) / last_j:.1%} lower compliance in this run.",
             color=ink, fontsize=11, weight="bold")
    fig.text(.085, .044,
             f"ENDR trained at 300 × 100 with σ = 13 and sampled the fine grid directly. "
             f"Early voxel values above the plotted range are clipped (initial J = {trace[0][1]:,.0f}).",
             fontsize=9, color="#475569")
    fig.savefig(RESULTS / "voxel-vs-endr-900x300.png", dpi=210, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
