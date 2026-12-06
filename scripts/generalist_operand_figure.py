"""Plot support for the training mechanism and its transfer to free answers."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from loopqwen.io import read
from scripts.generalist_operand_data import FOLDER, SEEDS

NAMES = {
    "commonsense": "Commonsense",
    "deduction": "Deduction",
    "financial-reports": "Reports",
    "grade-school-math": "School math",
    "instruction-following": "Instructions",
    "science": "Science",
    "story-comprehension": "Stories",
}


def point(ax, x, y, interval, **kw):
    lo, hi = interval
    ax.errorbar(
        x * 100,
        y,
        xerr=[[max(0, x - lo) * 100], [max(0, hi - x) * 100]],
        capsize=2,
        ms=4,
        linewidth=0.9,
        **kw,
    )


def main():
    res = read(FOLDER / "result.json")
    diag = read(FOLDER / "error-analysis.json")
    fig, (one, two) = plt.subplots(
        1,
        2,
        figsize=(7.9, 3.2),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.18, 1]},
    )
    for i, (s, color) in enumerate(zip(SEEDS, ("#245975", "#a34425"), strict=True)):
        arm = f"operand-aligned-{s}-1536-q8"
        fam = res["comparisons"][arm]["content_vs_base"]["families"]
        for j, k in enumerate(NAMES):
            e = fam[k]
            point(
                one,
                e["gain"],
                j + (i - 0.5) * 0.22,
                e["interval"],
                fmt="o" if not i else "s",
                color=color,
                label=f"Order {s}" if j == 0 else None,
            )
        for j, k in enumerate(("training", "development", "free")):
            if k == "free":
                e = res["comparisons"][arm]["numeric_vs_hard"]
                x, ci = e["gain"], e["interval"]
            else:
                e = diag["paired_probes"].get(arm + "/" + k)
                if not e or e["paired_sources"] != e["planned_sources"]:
                    continue
                x, ci = e["source_average_gain"], e["paired_interval"]
            point(
                two, x, j + (i - 0.5) * 0.16, ci, fmt="o" if not i else "s", color=color
            )
    one.set(
        yticks=np.arange(len(NAMES)),
        yticklabels=list(NAMES.values()),
        xlabel="Aligned minus Base (percentage points)",
        title="Free answer content, 32 per family",
    )
    one.legend(frameon=False, fontsize=7)
    two.set(
        yticks=[0, 1, 2],
        yticklabels=["Training prefix", "Unseen prefix", "Free answer"],
        xlabel="Aligned minus hard-only (points)",
        title="Operand selection and delivery",
    )
    for ax in (one, two):
        ax.invert_yaxis()
        ax.axvline(0, color="#666", linewidth=0.7)
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.title.set_fontsize(10)
        ax.xaxis.label.set_size(8)
    fig.savefig(
        Path("paper/generalist/operand-alignment.pdf"),
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
