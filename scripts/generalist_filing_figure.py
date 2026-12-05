"""Plot complete company jobs by the evidence supplied during fitting and at service."""

from pathlib import Path

from matplotlib import pyplot as plt

from loopqwen.io import read
from scripts.generalist_filing_campaign import ARMS, FOLDER, PARENT


def main():
    data = read(FOLDER / "result.json")
    models = ("base", PARENT, ARMS[1], ARMS[0])
    labels = (
        "Untouched Base",
        "Positive parent",
        "Trained on table",
        "Trained on filing",
    )
    fig, (counts, effects) = plt.subplots(
        1,
        2,
        figsize=(7.6, 2.8),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.25, 1]},
    )
    for i, name in enumerate(models):
        row = data["arms"][name]
        compact = row["workload"]["correct"]["exhibits"]
        expanded = row["expanded"]
        counts.plot([compact, expanded], [i, i], color="#929eab", zorder=1)
        counts.scatter(
            compact,
            i,
            s=55,
            facecolors="white",
            edgecolors="#345771",
            label="Table" if i == 0 else None,
            zorder=2,
        )
        counts.scatter(
            expanded,
            i,
            s=22,
            color="#22745b",
            marker="D",
            label="Table + filing" if i == 0 else None,
            zorder=3,
        )
        left, right = [100 * n for n in row["change_with_context"]["interval"]]
        point = 100 * row["change_with_context"]["gain"]
        effects.errorbar(
            point,
            i,
            xerr=[[point - left], [right - point]],
            fmt="o",
            markersize=4.5,
            capsize=3,
            color="#345771",
        )
    counts.set(
        xlim=(-2, 66),
        xticks=[0, 16, 32, 48, 64],
        yticks=range(4),
        yticklabels=labels,
        xlabel="Complete companies out of 64",
    )
    counts.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncols=2,
        fontsize=8,
        frameon=False,
    )
    effects.axvline(0, color="#767676", linestyle=":", linewidth=1)
    effects.set(
        yticks=range(4),
        yticklabels=[],
        xlabel="Change in percentage points",
        title="Adding the filing at test time",
    )
    for ax in (counts, effects):
        ax.set_ylim(3.6, -0.6)
        ax.grid(axis="x", alpha=0.15)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.savefig(
        Path("paper/generalist/filing-context.pdf"),
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
