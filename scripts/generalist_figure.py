"""Render the paired development and token-cost comparison from completed receipts."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from loopqwen.io import read
from scripts.generalist_material import OUT


def plot(arm, dest):
    report = read(OUT / "comparison/development/thinking" / (arm + ".json"))
    summary = report["primary"]["families"]
    screen = report["screen"]["families"]
    labels = {
        "financial-reports": "Financial reports",
        "grade-school-math": "School mathematics",
        "instruction-following": "Instruction following",
        "deduction": "Deduction",
        "commonsense": "Commonsense",
        "science": "Science",
        "story-comprehension": "Story comprehension",
    }
    ys = np.arange(len(labels))
    fig, (ax, cost) = plt.subplots(
        1, 2, figsize=(9.2, 3.7), width_ratios=[1.5, 1], layout="constrained"
    )
    for key, y in zip(labels, ys, strict=True):
        row = summary[key]
        low, high = np.asarray(row["interval"]) * 100
        ax.plot([low, high], [y, y], c="#88969e", lw=1.6)
        ax.scatter(
            100 * row["gain"],
            y,
            c="#184b61",
            s=24,
            zorder=4,
            label="Exact delivery" if y == 0 else None,
        )
        ax.scatter(
            100 * screen[key]["gain"],
            y - 0.17,
            c="#bc5835",
            s=21,
            marker="D",
            label="Content screen" if y == 0 else None,
            zorder=3,
        )
    ax.axvline(0, color="#8b9296", lw=1, ls=":")
    ax.set_yticks(ys, labels.values())
    ax.invert_yaxis()
    ax.set_xlabel("Difference from Base (percentage points)")
    ax.set_title("Answers across seven domains", loc="left", fontsize=12)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    for i, name in enumerate(("base", arm)):
        batches = [
            read(p)
            for p in (OUT / "generation/development/thinking/batch-8" / name).glob(
                "*.json"
            )
        ]
        if sum(len(b["rows"]) for b in batches) != 224:
            raise ValueError(name)
        pre = sum(b["performance"]["prompt_time"] for b in batches)
        dec = sum(b["performance"]["decode_time"] for b in batches)
        wall = sum(b["batch_seconds"] for b in batches)
        cost.bar(i, pre, color="#8ba2ac", label="Prefill" if not i else None)
        cost.bar(i, dec, bottom=pre, color="#184b61", label="Decode" if not i else None)
        cost.bar(
            i,
            wall - dec - pre,
            bottom=pre + dec,
            color="#dae1e4",
            label="Other" if not i else None,
        )
        cost.annotate(
            f"{wall:.1f} s",
            (i, wall),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    cost.set_xticks([0, 1], ["Base (BF16)", "Student (int4)"])
    cost.set_ylim(0, 320)
    cost.set_ylabel("Seconds per 224-request workload")
    cost.set_title("Measured batch service time", loc="left", fontsize=12)
    cost.legend(frameon=False, fontsize=8)
    for a in (ax, cost):
        for k in ("top", "right"):
            a.spines[k].set_visible(False)
    fig.savefig(dest, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def trajectory(dest):
    arms = {
        "base": "Base\nBF16",
        "seed-12031-768": "SFT 768\nint4",
        "seed-12031-3072": "SFT 3,072\nint4",
        "distilled-12031-1024": "Distill 1,024\nint4",
        "distilled-12031-1024-q8": "Distill 1,024\nint8",
        "distilled-12031-4096": "Distill 4,096\nint4",
        "distilled-12031-4096-q8": "Distill 4,096\nint8",
    }
    labels = {
        "commonsense": "Commonsense",
        "deduction": "Deduction",
        "financial-reports": "Financial reports",
        "grade-school-math": "School mathematics",
        "instruction-following": "Instruction following",
        "science": "Science",
        "story-comprehension": "Story comprehension",
    }
    matrix = []
    for arm in arms:
        data = read(OUT / "scores/development/thinking/batch-8" / (arm + ".json"))[
            "families"
        ]
        if set(labels) != set(data) or any(d["n"] != 32 for d in data.values()):
            raise ValueError("Unequal domain enrollment")
        matrix.append([data[f]["correct"] for f in labels])
    data = np.array(matrix).T
    colors = data - data[:, :1]
    fig, ax = plt.subplots(figsize=(7.7, 3.05), layout="constrained")
    image = ax.imshow(colors, cmap="RdBu", vmin=-24, vmax=24, aspect="auto")
    for (i, j), n in np.ndenumerate(data):
        ax.text(
            j,
            i,
            str(n),
            ha="center",
            va="center",
            color="white" if abs(colors[i, j]) >= 16 else "#182633",
        )
    ax.set_xticks(range(len(arms)), arms.values(), fontsize=8)
    ax.set_yticks(range(len(labels)), labels.values(), fontsize=9)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cbar = fig.colorbar(image, ax=ax, shrink=0.83, pad=0.025)
    cbar.set_label("Change from Base (answers)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    fig.savefig(dest, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    if args.arm == "trajectory":
        trajectory(args.dest)
    else:
        plot(args.arm, args.dest)
