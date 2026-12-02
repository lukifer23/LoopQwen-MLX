"""Render the independent paired-memory and document-routing results from locked scores."""

import matplotlib.pyplot as plt
import numpy as np
from loopqwen.io import read
from scripts.paired_successor_data import OUT as MEMORY
from scripts.routing_successor_data import OUT as ROUTING
from pathlib import Path

DST = Path("paper/loopqwen-v3")


def memory_figure():
    m = read(MEMORY / "result.json")["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3), sharey=True, layout="constrained")
    colors = ["#41546a", "#b57735", "#17745e"]
    for ax, regime, title in zip(
        axes, ("gdn", "full"), ("Recurrent state only", "Full hybrid cache")
    ):
        for off, (arm, label) in enumerate(
            zip(
                ("base", "twin", "mixed"),
                ("Untouched Base", "Full-cache twin", "Mixed carry"),
            )
        ):
            x = np.arange(3) + (off - 1) * 0.22
            vals = [m[f"{arm}/{n}/{regime}"] for n in (6, 12, 24)]
            y = np.array([r["interval"]["points"] for r in vals])
            lo = np.array([r["interval"]["lo"] for r in vals])
            hi = np.array([r["interval"]["hi"] for r in vals])
            ax.bar(x, y, 0.21, color=colors[off], label=label)
            ax.errorbar(
                x,
                y,
                yerr=[y - lo, hi - y],
                fmt="none",
                ecolor="#15202a",
                capsize=2,
                lw=0.75,
            )
        ax.set(
            title=title,
            xticks=range(3),
            xticklabels=["6", "12", "24"],
            xlabel="Live facts",
            ylim=(0, 105),
        )
    axes[0].set_ylabel("Strict code accuracy (%)")
    axes[1].legend(fontsize=7)
    fig.savefig(DST / "fig-paired-memory.png", dpi=200)
    plt.close(fig)


def routing_figure():
    colors = ["#41546a", "#b57735", "#17745e"]
    r = read(ROUTING / "result.json")
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.1), sharey=True, layout="constrained")
    for ax, split, title in zip(
        axes,
        ("primary", "unseen", "wording"),
        ("Selected move depth", "Unseen move depth", "Held-out wording"),
    ):
        ss = r[split]["summary"]
        for i, (arm, label) in enumerate(
            zip(("base", "k1", "k2"), ("Base", "K1 twin", "K2 loop"))
        ):
            vals = [ss[arm + "/" + m] for m in ("answer", "trace")]
            ax.bar(
                np.arange(2) + (i - 1) * 0.22,
                [100 * x["correct"] / x["n"] for x in vals],
                0.2,
                color=colors[i],
                label=label,
            )
        ax.set(
            title=title, xticks=[0, 1], xticklabels=["Answer", "Trace"], ylim=(0, 104)
        )
    axes[0].set_ylabel("Strict final-station accuracy (%)")
    axes[-1].legend(fontsize=7)
    fig.savefig(DST / "fig-paired-routing.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "figure", nargs="?", choices=["memory", "routing", "both"], default="both"
    )
    figure = parser.parse_args().figure
    if figure in ("memory", "both"):
        memory_figure()
    if figure in ("routing", "both"):
        routing_figure()
