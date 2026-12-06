"""Plot paired ordinary effects and changed versus stable financial answers."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from loopqwen.io import read
from scripts.generalist_modulation_fit import DEST, SEEDS
from scripts.generalist_service_scale_fit import PARENT

FAMILIES = {
    "commonsense": "Commonsense",
    "deduction": "Deduction",
    "financial-reports": "Report arithmetic",
    "grade-school-math": "School arithmetic",
    "instruction-following": "Instruction checks",
    "science": "Science",
    "story-comprehension": "Story reading",
}
COLORS = ("#116477", "#a34a2d")


def main():
    results = read(DEST / "result.json")
    edited = read(DEST / "edited-and-stable.json")["summary"]
    seeds = [s for s in SEEDS if str(s) in results["matched"]]
    if not seeds:
        raise ValueError("No completed matched order")
    fig, (ordinary, financial) = plt.subplots(
        1,
        2,
        figsize=(9, 3.5),
        gridspec_kw={"width_ratios": [1.14, 1]},
        layout="constrained",
    )
    for j, seed in enumerate(seeds):
        record = results["matched"][str(seed)]["content"]
        for i, key in enumerate([*FAMILIES, None]):
            row = record["families"][key] if key else record
            low, high = np.array(row["interval"]) * 100
            value = 100 * row["gain"]
            ordinary.errorbar(
                value,
                i + (j - (len(seeds) - 1) / 2) * 0.27,
                xerr=[[value - low], [high - value]],
                fmt=("o", "s")[j],
                markersize=4,
                capsize=2,
                linewidth=1,
                color=COLORS[j],
                label=f"Order {seed}" if i == 0 else None,
            )
    ordinary.axvline(0, lw=0.8, color="#606060", zorder=0)
    ordinary.axhline(6.5, lw=0.6, color="#999999")
    ordinary.set(
        yticks=range(8),
        yticklabels=[*FAMILIES.values(), "All 224 requests"],
        ylim=(7.55, -0.6),
        xlabel="Conditional minus static (percentage points)",
        title="Ordinary requests",
    )
    ordinary.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=2,
        frameon=False,
        fontsize=7,
    )
    readers = [
        PARENT,
        *(a for a in results["completed"] if any(str(s) in a for s in seeds)),
    ]
    names = ["Parent"] + [
        ("Static" if "-static-" in a else "Conditional") + " " + a.split("-")[2]
        for a in readers[1:]
    ]
    for j, (field, label, mark, color) in enumerate(
        (
            ("affected_pair", "Edited pair", "o", "#116477"),
            ("stable_pair", "Stable pair", "^", "#a34a2d"),
            ("complete", "All four", "s", "#444444"),
        )
    ):
        values = [edited[a]["totals"][field] for a in readers]
        financial.scatter(
            values,
            np.arange(len(readers)) + (j - 1) * 0.12,
            marker=mark,
            color=color,
            label=label,
            s=27,
        )
    financial.set(
        yticks=range(len(names)),
        yticklabels=names,
        ylim=(len(names) - 0.45, -0.55),
        xlim=(0, 116),
        xticks=[0, 20, 40, 60, 80, 100, 116],
        xlabel="Correct sources (of 116)",
        title="Revised financial sources",
    )
    financial.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=3,
        columnspacing=0.7,
        handletextpad=0.3,
        frameon=False,
        fontsize=7,
    )
    for axis in (ordinary, financial):
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=8)
        axis.grid(axis="x", alpha=0.13)
        axis.set_axisbelow(True)
        axis.title.set_fontsize(11)
        axis.xaxis.label.set_size(8)
    fig.savefig(
        Path("paper/generalist/rank-modulation.pdf"),
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
