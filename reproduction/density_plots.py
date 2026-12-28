"""Render comparisons of saved density fields without importing the solver."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULTS = Path(__file__).resolve().parent / "results"


def density_panel(filename, title, matrix, fields, metrics, compliance_key="verified_compliance"):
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
                    f"{label}\nJ = {row[compliance_key]:.3f}   V = {row['volume']:.4f}",
                    fontsize=10,
                )
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(RESULTS / filename, dpi=175)
    plt.close(fig)
