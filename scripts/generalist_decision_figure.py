"""Draw training imitation and paired source transfer at both fitted orders."""

from pathlib import Path

from matplotlib import pyplot as plt

from loopqwen.io import read
from scripts.generalist_decision_results import HARD
from scripts.generalist_decision_teacher import ARMS, FOLDER, SEEDS


def main():
    result = read(FOLDER / "result.json")
    fig, (fit, service) = plt.subplots(1, 2, figsize=(7.6, 2.8), layout="constrained")
    for i, (arm, hard, seed, color) in enumerate(
        zip(ARMS, HARD, SEEDS, ("#215c77", "#ae4d2c"), strict=True)
    ):
        groups = [
            read(FOLDER / "fidelity" / (a + ".json"))["families"]["all"]
            for a in (hard, arm)
        ]
        for j, g in enumerate(groups):
            fit.scatter(
                g["mean_kl"],
                g["certified_correct"] / g["certified"] * 100,
                color=color,
                marker="D" if j else "o",
                facecolor=color if j else "white",
                zorder=3,
            )
        fit.plot(
            [g["mean_kl"] for g in groups],
            [100 * g["certified_correct"] / g["certified"] for g in groups],
            color=color,
        )
        rows = result["comparisons"][arm]
        hard_deltas = rows["paired"][hard]
        for j, entry in enumerate(
            [
                hard_deltas["ordinary"],
                hard_deltas["exhibits"],
                hard_deltas["calculator-tatqa"],
                rows["matched_primary"],
                hard_deltas["expanded"],
            ]
        ):
            val = 100 * entry["gain"]
            lo, hi = [100 * v for v in entry["interval"]]
            service.errorbar(
                val,
                j + (i - 0.5) * 0.20,
                xerr=[[val - lo], [hi - val]],
                fmt="o",
                color=color,
                ms=4,
                capsize=2,
                label=f"Order {seed}" if j == 0 else None,
            )
    fit.set(
        xlabel="Teacher-to-reader KL (nats per position)",
        ylabel="Certified training answers retained (%)",
        title="Training trajectories",
    )
    service.axvline(0, color="#555555", lw=0.7)
    service.set(
        yticks=range(5),
        yticklabels=[
            "Ordinary",
            "FinQA",
            "TAT-QA",
            "Pooled primary",
            "Expanded filing",
        ],
        xlabel="Guided minus hard-only (percentage points)",
        title="Complete held-out jobs",
    )
    service.invert_yaxis()
    service.legend(frameon=False, fontsize=7)
    for ax in (fit, service):
        ax.grid(alpha=0.14)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
        ax.title.set_size(10)
    fig.savefig(
        Path("paper/generalist/decision-distillation.pdf"),
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
