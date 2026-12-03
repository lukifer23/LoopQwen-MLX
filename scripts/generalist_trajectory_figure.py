"""Plot the observed trade between extra training and extra decoding on the shared workload."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from loopqwen.io import read
from scripts.generalist_trajectory_extension import FOLDER, MODES

COLORS = {"full": "#235B75", "answer": "#B14F23"}


def plot():
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(8.5, 3.55), constrained_layout=True
    )
    labels = {0: "512 short", 1: "512 long", 2: "2,048 short", 3: "2,048 long"}
    markers = ("o", "^", "s", "D")
    for mode in MODES:
        rec = read(FOLDER / f"training-or-decode-{mode}.json")
        arm = f"trajectory-{mode}-12031-2048-q8"
        long = read(FOLDER / "extension-thinking-long.json")["workload"][arm]
        for j, p in enumerate(
            [
                *rec["points"],
                {"service_seconds": long["seconds"], "exact": long["exact"]},
            ]
        ):
            left.scatter(
                p["service_seconds"],
                p["exact"],
                marker=markers[j],
                c=COLORS[mode],
                s=50,
                edgecolors="white",
                linewidths=0.6,
                zorder=4,
            )
        c = rec["comparisons"]["early_long"]
        counts = np.arange(1, 65)
        # Positive values are worker seconds saved by training then serving the short policy.
        saving = (c["saving_per_224_seconds"] * counts - c["added_fit_seconds"]) / 60
        right.plot(counts, saving, color=COLORS[mode], linewidth=2)
        crossing = c["timing_crossing_224_request_workloads"]
        if crossing is not None and 1 <= crossing <= counts[-1]:
            right.scatter([crossing], [0], color=COLORS[mode], s=20, zorder=3)
    left.set(
        title="Matched fitted readers",
        ylim=(83, 92.5),
        xlabel="Seconds per 224 requests",
        ylabel="Exact answers out of 224",
    )
    left.grid(axis="y", alpha=0.2)
    styles = [
        Line2D([], [], marker=m, color="#333333", linestyle="", label=labels[j])
        for j, m in enumerate(markers)
    ]
    left.legend(handles=styles, fontsize=7.5, frameon=False, loc="upper left")
    right.axhline(0, color="#727272", linewidth=0.8)
    right.set_xlim(1, 64)
    right.set(
        title="Training once and serving short",
        xlabel="Repeated 224-request workloads",
        ylabel="Minutes saved vs. 512 updates + long decode",
    )
    right.legend(
        handles=[
            Line2D([], [], color=COLORS[m], linewidth=2, label=label)
            for m, label in zip(MODES, ("Trajectory loss", "Answer loss"), strict=True)
        ],
        frameon=False,
        fontsize=8,
    )
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(
        Path("paper/generalist/trajectory-compute.pdf"),
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    plot()
