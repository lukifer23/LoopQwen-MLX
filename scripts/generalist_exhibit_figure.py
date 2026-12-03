"""Plot complete revised exhibits and the changes caused by supplying source operands."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt

from loopqwen.io import read
from scripts.generalist_calculator_results import FOLDER


def main():
    plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42})
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.2, 3.3), constrained_layout=True)
    labels = ["Nearest", "Nearest +\nheadings", "Eight\nupright", "Eight +\ntranspose"]
    keys = ["original", "top_one_aligned", "eight_upright", "eight_aligned"]
    x = np.arange(len(keys))
    for split, name, color, offset in (
        ("development", "FinQA (64 companies)", "#215578", -0.19),
        ("transfer", "TAT-QA (52 tables)", "#D07436", 0.19),
    ):
        results = read(FOLDER / f"heading-alignment-{split}.json")["reports"]
        bars = left.bar(
            x + offset,
            [
                100 * results[k]["counts"]["complete"] / len(results[k]["groups"])
                for k in keys
            ],
            0.36,
            color=color,
            label=name,
        )
        left.bar_label(
            bars,
            labels=[str(results[k]["counts"]["complete"]) for k in keys],
            padding=2,
            fontsize=8,
        )
    left.set_xticks(x, labels)
    left.set(
        ylabel="Complete four-answer groups (%)",
        ylim=(0, 54),
        title="Public headings and worked programs",
    )
    left.legend(fontsize=7.5, loc="upper left", frameon=False)
    stages = ["deployed", "source_cells", "source_program", "both"]
    for file, name, color, pos in (
        ("retrieved-program-interventions.json", "Nearest", "#8C9CA7", -0.19),
        ("aligned-program-interventions.json", "Eight + transpose", "#215578", 0.19),
    ):
        counts = read(FOLDER / file)["complete"]
        bars = right.bar(
            x + pos, [counts[k] for k in stages], 0.36, color=color, label=name
        )
        right.bar_label(bars, padding=2, fontsize=8)
    right.set_xticks(
        x, ["Deployed", "Supply\ncells", "Supply\nprogram", "Supply\nboth"]
    )
    right.set(
        ylabel="Complete FinQA companies (of 64)",
        ylim=(0, 78),
        title="Privileged component interventions",
    )
    right.legend(loc="upper left", frameon=False, fontsize=7.5)
    for ax in (left, right):
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    fig.savefig(
        Path("paper/generalist/exhibit-alignment.pdf"),
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def generated_programs():
    from scripts.generalist_calculator_results import PARENT

    root = FOLDER / "agreement"
    filename = PARENT + ".json"
    groups = read(root / "plan-effects/exhibits" / filename)["complete"]
    switches = read(root / "switches/exhibits" / filename)["policies"]["grounded"]
    plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42})
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.6, 3.0), constrained_layout=True)
    methods = ["native", "execute", "execute_and_lookup", "retrieved", "grounded"]
    labels = [
        "Native delivery",
        "Execute native plan",
        "Execute + named cells",
        "Retrieve and execute",
        "Grounded native or retrieved",
    ]
    heights = np.arange(len(methods))
    bars = left.barh(
        heights,
        [groups[k] for k in methods],
        color=["#88969f", "#6089a3", "#39799c", "#bc8054", "#2d645a"],
    )
    left.bar_label(bars, padding=3)
    left.set_yticks(heights, labels)
    left.invert_yaxis()
    left.set(
        xlim=(0, 40),
        xlabel="Complete companies out of 64",
        title="Four decisions per company",
    )
    keys = [
        "grounded",
        "longest_prompt",
        "longest_generation",
        "lowest_retrieval_score",
    ]
    labels = [
        "Operands in source",
        "Longest prompt",
        "Longest reply",
        "Lowest retrieval score",
    ]
    positions = np.arange(len(keys))
    for sign, category, color, label in [
        (1, "rescues", "#2d796d", "Rescues"),
        (-1, "spoils", "#b65e40", "Spoils"),
    ]:
        bars = right.barh(
            positions,
            [sign * switches[k]["switches"][category] for k in keys],
            color=color,
            label=label,
        )
        right.bar_label(
            bars,
            labels=[str(switches[k]["switches"][category]) for k in keys],
            padding=2,
        )
    right.set_yticks(positions, labels)
    right.invert_yaxis()
    right.axvline(0, color="#394147", linewidth=0.8)
    right.set(
        xlim=(-16, 33),
        xlabel="Individual decisions (88 switches per rule)",
        title="Switching away from retrieval",
    )
    right.legend(loc="lower right", bbox_to_anchor=(1, -0.33), ncol=2, frameon=False)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(
        "paper/generalist/generated-programs.pdf",
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated-programs", action="store_true")
    generated_programs() if parser.parse_args().generated_programs else main()
