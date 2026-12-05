"""Compute paired workload timing and bounds for isolated amended-document commands."""

from math import comb
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from loopqwen.io import digest, read, save
from scripts.generalist_revision_service import ARM, DEST


def binomial_tail_quantile(target, successes, trials):
    # Invert P(X >= successes) directly on these small binomial panels.
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        tail = sum(
            comb(trials, j) * p**j * (1 - p) ** (trials - j)
            for j in range(successes, trials + 1)
        )
        if tail < target:
            lo = p
        else:
            hi = p
    return (lo + hi) / 2


def main():
    original = read(DEST / "service.json")
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.9), constrained_layout=True)
    for ix, (split, title) in enumerate(
        (("exhibits", "FinQA"), ("calculator-tatqa", "TAT-QA"))
    ):
        paths = sorted((DEST / "timing" / split).glob("*.json"))
        if len(paths) != 12:
            raise ValueError("Incomplete registered timing sample")
        sources = [read(p) for p in paths]
        costs = np.zeros((len(sources), 2, 2))
        for j, s in enumerate(sources):
            for r in s["replies"]:
                costs[j, r["edition"], int(r["mode"] == "cached")] += r["seconds"]
        totals = costs.sum(axis=0)
        ratios = 1 - totals[:, 1] / totals[:, 0]
        rng = np.random.default_rng(7119)
        sample = costs[rng.integers(0, len(sources), size=(20000, len(sources)))].sum(
            axis=1
        )
        intervals = np.quantile(
            1 - sample[:, :, 1] / sample[:, :, 0], [0.025, 0.975], axis=0
        )
        prior = original["totals"][split]
        for i in (0, 1):
            for j, m in enumerate(("fresh", "cached")):
                if not np.isclose(totals[i, j], prior[f"{m}_{i}_seconds"]):
                    raise ValueError("Total price changed")
        result = read(DEST / split / (ARM + ".json"))
        effect = result["effect"]
        n = result["groups"]
        k, s = effect["rescues"], effect["spoils"]
        low = binomial_tail_quantile(0.025, k, n) if k else 0.0
        high = binomial_tail_quantile(0.975, s + 1, n) if s < n else 1.0
        out[split] = dict(
            sources={str(p): digest(p) for p in paths},
            seconds=totals.tolist(),
            savings=ratios.tolist(),
            time_savings_paired_interval=intervals.T.tolist(),
            per_document_job_median=np.median(costs, axis=0).tolist(),
            per_document_job_p95=np.quantile(costs, 0.95, axis=0).tolist(),
            quality_source=digest(DEST / split / (ARM + ".json")),
            quality_bootstrap=effect,
            conservative_quality_lower=low - high,
            passes_registered=bool(effect["interval"][0] > -0.03 and ratios[1] >= 0.2),
        )
        ax = axes[ix]
        for j, (mode, label, color) in enumerate(
            [
                ("fresh", "Fresh read", "#497b99"),
                ("cached", "Saved calculation", "#397451"),
            ]
        ):
            bars = ax.bar(
                np.arange(2) + (j - 0.5) * 0.35,
                totals[:, j],
                0.34,
                color=color,
                label=label,
            )
            ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
        ax.set(
            title=title + " (12 sources)",
            ylabel="Wall seconds for 24 requests",
            ylim=(0, 39),
        )
        ax.set_xticks([0, 1], ["Original edition", "Amended edition"])
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].legend(loc="upper center", fontsize=7, ncol=2, frameon=False)
    figure = Path("paper/generalist/revision-service.pdf")
    fig.savefig(figure, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    save(
        DEST / "frontier.json",
        dict(
            service=digest(DEST / "service.json"),
            panels=out,
            figure=digest(figure),
            scope="Time intervals bootstrap source-paired costs on each 12-source panel. Complete-group bounds use all enrolled worlds. Conservative one-sided lower bound subtracts a 97.5% Clopper-Pearson upper spoil probability from the corresponding lower rescue probability.",
        ),
    )
    for split, d in out.items():
        print(
            split,
            d["savings"],
            d["time_savings_paired_interval"],
            d["conservative_quality_lower"],
            d["passes_registered"],
        )


if __name__ == "__main__":
    main()
