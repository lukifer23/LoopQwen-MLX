"""Plot measured outcomes for one shared release per row on the same 340 jobs."""

from pathlib import Path

from matplotlib import pyplot as plt

from loopqwen.io import read
from scripts.generalist_anchor_campaign import PROGRAM
from scripts.generalist_anchor_data import ACTORS, FOLDER
from scripts.generalist_calculator_results import PARENT
from scripts.generalist_rehearsal_repeat import ARM


def figure():
    workload = read(FOLDER / "workload.json")["arms"]
    models = ("base", PARENT, PROGRAM, *ACTORS, ARM)
    labels = (
        "Untouched Base",
        "Preference",
        "Program parent",
        "Rehearsal · seed 1",
        "Rehearsal + KL",
        "Rehearsal · seed 2",
    )
    colors = ("#697986", "#526981", "#75644e", "#267352", "#6c5792", "#267352")
    panels = (
        ("ordinary", 224, "Ordinary exact"),
        ("exhibits", 64, "FinQA complete"),
        ("calculator-tatqa", 52, "TAT-QA complete"),
        (None, None, "Service seconds"),
    )
    fig, axes = plt.subplots(
        1, 4, figsize=(8.55, 2.8), sharey=True, layout="constrained"
    )
    for ax, (key, total, title) in zip(axes, panels, strict=True):
        values = [
            workload[arm]["correct"][key] if key else workload[arm]["total_seconds"]
            for arm in models
        ]
        bars = ax.barh(range(len(models)), values, color=colors, height=0.55)
        for bar, value in zip(bars, values, strict=True):
            ax.annotate(
                str(round(value)),
                (value, bar.get_y() + bar.get_height() / 2),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
            )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(f"of {total}" if total else "688 requests", fontsize=9)
        ax.set_xlim(0, max(values) * 1.34)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=0.12)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(models)), labels, fontsize=8)
    axes[0].invert_yaxis()
    output = Path("paper/generalist/rehearsal-workload.pdf")
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    figure()
