"""Plot fitted target exposure and the common measured 688-request service frontier."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

from loopqwen.io import read
from scripts.generalist_service_scale_fit import FOLDER, MODES, PARENT

COLORS = ("#1b6577", "#a35335", "#61824d", "#727782")


def main():
    w = read(FOLDER / "target-allocation.json")["mean_per_update_loss_weight"]
    measured = read(FOLDER / "long-portfolio/result.json")
    fig, (targets, service) = plt.subplots(
        1,
        2,
        figsize=(8.4, 3.25),
        gridspec_kw={"width_ratios": [0.95, 1.55]},
        layout="constrained",
    )
    names = ("Visible answer", "Private working", "Chat markers", "Continuation")
    for i, mode in enumerate(MODES):
        values = [
            w[mode]["answer"],
            w[mode]["working"],
            sum(w[mode][k] for k in ("close", "separator", "end")),
            w[mode]["continuation"],
        ]
        start = 0
        for val, name, color in zip(values, names, COLORS, strict=True):
            targets.barh(
                i,
                100 * val,
                left=100 * start,
                height=0.42,
                color=color,
                label=name if i == 0 else None,
            )
            if val > 0.15:
                targets.text(
                    100 * (start + val / 2),
                    i,
                    f"{val:.0%}",
                    color="white",
                    ha="center",
                    va="center",
                    fontsize=7,
                )
            start += val
    targets.set(
        yticks=[0, 1],
        yticklabels=["Compact", "Full"],
        ylim=(1.7, -0.7),
        xlim=(0, 100),
        title="Selected training targets",
        xlabel="Mean share of loss weight (%)",
    )
    targets.legend(
        loc="lower left", fontsize=7, frameon=False, ncol=2, columnspacing=0.8
    )
    rows = measured["rows"]
    seen = set()
    for a, r in rows.items():
        if a == "base":
            label, marker, color = "Untouched Base", "X", "#252525"
        elif a.startswith("scale-"):
            mode = a.split("-")[1]
            label, marker, color = (
                mode.capitalize() + " working",
                ("D" if mode == "compact" else "s"),
                COLORS[MODES.index(mode)],
            )
        elif a == PARENT:
            label, marker, color = "Training parent", "*", "#236e52"
        else:
            label, marker, color = "Earlier shared reader", "o", "#a8b0b2"
        service.scatter(
            r["seconds"],
            r["content"],
            c=color,
            marker=marker,
            s=54 if a == PARENT else 23,
            label=label if label not in seen else None,
            zorder=3 if label != "Earlier shared reader" else 1,
        )
        seen.add(label)
    line = sorted(
        (rows[a]["seconds"], rows[a]["content"])
        for a in measured["frontiers"]["content-retained"]
    )
    service.plot(
        *zip(*line, strict=True),
        color="#236e52",
        linewidth=1.1,
        label="Prose-qualified frontier",
        zorder=2,
    )
    service.set(
        xscale="log",
        xticks=[160, 200, 300, 450, 700],
        xlabel="Service seconds, log scale",
        ylabel="Successful jobs out of 340",
        title="One release across all three workloads",
    )
    service.xaxis.set_major_formatter(ScalarFormatter())
    service.xaxis.set_minor_formatter(plt.NullFormatter())
    service.legend(
        loc="lower left", fontsize=6.8, frameon=False, ncol=2, columnspacing=0.75
    )
    for ax in (targets, service):
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.title.set_fontsize(10)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
    fig.savefig(
        Path("paper/generalist/service-scale.pdf"),
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
