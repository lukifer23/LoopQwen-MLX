"""Plot the two fitted orders, prose margins and source-paired job differences."""

from pathlib import Path

from matplotlib import pyplot as plt

from loopqwen.io import read
from scripts.generalist_technical_results import FOLDER, PAIRS


def main():
    result = read(FOLDER / "result.json")
    fig, (loss, action) = plt.subplots(
        1,
        2,
        figsize=(7.6, 2.95),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.18]},
    )
    colors = ("#205676", "#a34926")
    for i, (book, mixed) in enumerate(PAIRS):
        color = colors[i]
        label = str((48109, 59117)[i])
        for j, metric in enumerate(("books", "documentation")):
            y = j * 2 + i * 0.52
            values = [
                result["arms"][arm]["retention"]["prose_penalties"][metric]
                for arm in (book, mixed)
            ]
            loss.plot(values, [y, y], color=color, lw=1.1)
            for k, v in enumerate(values):
                loss.scatter(
                    v,
                    y,
                    s=30,
                    marker="o" if k == 0 else "D",
                    facecolor="white" if k == 0 else color,
                    edgecolor=color,
                    zorder=3,
                )
        changes = result["comparisons"][mixed]["actions_vs_book"]
        for j, name in enumerate(
            ("ordinary", "exhibits", "calculator-tatqa", "expanded")
        ):
            row = changes[name]
            value = row["gain"] * 100
            low, high = [x * 100 for x in row["interval"]]
            action.errorbar(
                value,
                j + (i - 0.5) * 0.21,
                xerr=[[value - low], [high - value]],
                fmt="o" if i == 0 else "s",
                color=color,
                capsize=2,
                ms=3.5,
                label=label if j == 0 else None,
            )
    loss.axvline(0.10, linestyle=":", lw=1, color="#555555")
    loss.set(
        yticks=[0.26, 2.26],
        yticklabels=["Books", "Documentation"],
        title="Held-source prose",
        xlabel="NLL penalty relative to untouched Base",
    )
    loss.set_ylim(3.1, -0.8)
    action.axvline(0, linestyle=":", lw=1, color="#555555")
    action.set(
        yticks=range(4),
        yticklabels=["Ordinary", "FinQA", "TAT-QA", "Expanded FinQA"],
        title="Mixed minus book-only",
        xlabel="Complete-job difference (percentage points)",
    )
    action.set_ylim(3.6, -0.6)
    action.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, 1.44),
        ncols=2,
        frameon=False,
        fontsize=8,
        title="Training order",
        title_fontsize=8,
    )
    for ax in (loss, action):
        ax.grid(axis="x", alpha=0.13)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=8)
        ax.tick_params(axis="x", labelsize=8)
        ax.xaxis.label.set_size(8)
        ax.title.set_size(10)
    fig.savefig(
        Path("paper/generalist/technical-rehearsal.pdf"),
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
