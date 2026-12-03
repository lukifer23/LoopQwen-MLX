"""Render the paired development and token-cost comparison from completed receipts."""

import argparse
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from loopqwen.io import read
from scripts.generalist_material import OUT


def plot(arm, dest, *, control="base", reference_label="Base", model_label="Student"):
    pair = arm if control == "base" else arm + "-vs-" + control
    report = read(OUT / "comparison/development/thinking" / (pair + ".json"))
    if (report["candidate"], report["control"]) != (arm, control):
        raise ValueError("Different model comparison")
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
    ax.set_xlabel(f"Difference from {reference_label} (percentage points)")
    ax.set_title("Answers across seven domains", loc="left", fontsize=12)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    legend_labels = []
    for i, name in enumerate((control, arm)):
        batches = [
            read(p)
            for p in (OUT / "generation/development/thinking/batch-8" / name).glob(
                "*.json"
            )
        ]
        if sum(len(b["rows"]) for b in batches) != 224:
            raise ValueError(name)
        precision = {b["identity"]["quantization"].split("/")[0] for b in batches}
        if len(precision) != 1:
            raise ValueError("Mixed serving precision")
        bits = precision.pop()
        legend_labels.append(
            f"{(reference_label, model_label)[i]} ({'BF16' if bits == 'bf16' else bits})"
        )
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
    cost.set_xticks([0, 1], legend_labels)
    cost.set_ylim(0, 320)
    cost.set_ylabel("Seconds per 224-request workload")
    cost.set_title("Measured batch service time", loc="left", fontsize=12)
    cost.legend(frameon=False, fontsize=8)
    for a in (ax, cost):
        for k in ("top", "right"):
            a.spines[k].set_visible(False)
    fig.savefig(dest, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def preference_seeds(dest):
    families = [
        ("commonsense", "Commonsense"),
        ("deduction", "Deduction"),
        ("financial-reports", "Financial reports"),
        ("grade-school-math", "School arithmetic"),
        ("instruction-following", "Instructions"),
        ("science", "Science"),
        ("story-comprehension", "Story reading"),
    ]
    fig, axes = plt.subplots(
        1, 2, sharey=True, figsize=(7.1, 3.2), layout="constrained"
    )
    for ax, mode, title in zip(
        axes,
        ("thinking", "thinking-long"),
        ("Original allowance", "1,024-token allowance"),
        strict=True,
    ):
        filename = "preference-12031-2048-q8-and-preference-28019-2048-q8.json"
        data = read(OUT / "replication" / mode / filename)["results"]["content"][
            "families"
        ]
        ax.axvline(0, color="#777", lw=0.8, ls="--")
        for i, (key, label) in enumerate(families):
            d = data[key]
            if d["sources"] != 32:
                raise ValueError("Changed family panel")
            first, second = d["first"] - d["base"], d["second"] - d["base"]
            ax.plot([first, second], [i, i], lw=1, color="#8c918e")
            ax.scatter(
                first,
                i - 0.07,
                s=23,
                c="#1b6476",
                marker="o",
                label="First fit" if i == 0 else None,
            )
            ax.scatter(
                second,
                i + 0.07,
                s=28,
                c="#a75c2e",
                marker="x",
                label="Second fit" if i == 0 else None,
            )
        ax.set(
            xlim=(-15, 30),
            xticks=[-10, 0, 10, 20],
            yticks=range(len(families)),
            yticklabels=[s for _, s in families],
            title=title,
            xlabel="Net screened answers vs Base / 32",
        )
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    axes[-1].legend(loc="lower right", fontsize=8, frameon=False)
    fig.savefig(dest, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def exhibit_grounding(dest):
    report = read(OUT / "calculator-learning/retrieved-program-interventions.json")
    conditions = [
        ("deployed", "Retrieved example"),
        ("source_program", "Supply the program"),
        ("source_cells", "Supply the cell bindings"),
        ("both", "Supply both"),
    ]
    # Each world contributes both editions. Both named lookup forks must also pass.
    rows = report["rows"]
    worlds = sorted({r["id"].rsplit("/", 2)[0] for r in rows})
    if len(worlds) != 64 or len(rows) != 128:
        raise ValueError("Incomplete exhibit intervention")
    fig, (groups, effects) = plt.subplots(
        1, 2, figsize=(7.4, 2.5), layout="constrained"
    )
    for i, (key, label) in enumerate(conditions):
        n = sum(
            all(
                r["conditions"][key]["correct"]
                for r in rows
                if r["id"].rsplit("/", 2)[0] == w
            )
            for w in worlds
        )
        if n != report["complete"][key]:
            raise ValueError("Computed exhibit groups differ")
        groups.barh(i, n, height=0.54, color="#165670" if i == 0 else "#92b9b4")
        groups.text(n + 0.9, i, str(n), va="center", fontsize=8)
        if i:
            d = report["paired_vs_deployment"][key]
            lo, hi = np.array(d["interval"]) * 100
            gain = d["gain"] * 100
            effects.errorbar(
                gain,
                i,
                xerr=[[gain - lo], [hi - gain]],
                fmt="o",
                ms=4,
                color="#8e4d2c",
                capsize=3,
            )
    groups.set(
        yticks=range(4),
        yticklabels=[x[1] for x in conditions],
        xlim=(0, 71),
        xlabel="Complete four-answer groups / 64",
    )
    effects.axvline(0, lw=0.7, color="gray")
    effects.set(
        yticks=[], xlim=(-4, 100), xlabel="Gain over retrieval (points, 95% interval)"
    )
    for ax in (groups, effects):
        ax.set_ylim(3.55, -0.55)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(
        dest, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


def trajectory(dest):
    arms = {
        "base": "Base\nBF16",
        "seed-12031-768": "SFT 768\nint4",
        "seed-12031-768-q8": "SFT 768\nint8",
        "seed-12031-3072": "SFT 3,072\nint4",
        "seed-12031-3072-q8": "SFT 3,072\nint8",
        "distilled-12031-1024": "Distill 1,024\nint4",
        "distilled-12031-1024-q8": "Distill 1,024\nint8",
        "distilled-12031-4096": "Distill 4,096\nint4",
        "distilled-12031-4096-q8": "Distill 4,096\nint8",
        "preference-12031-512-q8": "Pref. 512\nint8",
        "preference-12031-2048-q8": "Pref. 2,048\nint8",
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
    fig, ax = plt.subplots(figsize=(10.5, 3.6), layout="constrained")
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


def allowance(dest):
    arm = "distilled-12031-4096-q8"
    reports = [
        read(OUT / "comparison/development" / protocol / (arm + ".json"))
        for protocol in ("thinking", "thinking-long")
    ]
    names = {
        "commonsense": "Commonsense",
        "deduction": "Deduction",
        "financial-reports": "Financial reports",
        "grade-school-math": "School math",
        "instruction-following": "Instruction following",
        "science": "Science",
        "story-comprehension": "Story comprehension",
    }
    fig, axes = plt.subplots(
        1, 2, figsize=(8.0, 3.35), sharey=True, layout="constrained"
    )
    for ax, measure, title in zip(
        axes, ("primary", "screen"), ("Exact delivery", "Content screen"), strict=True
    ):
        ax.axvline(0, color="0.65", lw=0.8)
        for y, name in enumerate(names):
            short, long = [r[measure]["families"][name] for r in reports]
            d, e = [100 * r["gain"] for r in (short, long)]
            ax.plot([d, e], [y, y], lw=1.4, color="#aabac1")
            ax.scatter(
                d,
                y,
                s=44,
                facecolor="white",
                edgecolor="#29566a",
                label="Original allowance" if y == 0 else None,
                zorder=2,
            )
            ax.scatter(
                e,
                y,
                s=28,
                marker="D",
                color="#9e4728",
                label="1,024 tokens" if y == 0 else None,
                zorder=3,
            )
        ax.set(
            xlim=(-50, 105),
            xticks=(-50, 0, 50, 100),
            xlabel="Student minus Base (points)",
        )
        ax.set_title(title, loc="left", fontsize=11)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(7), names.values())
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right", fontsize=7, frameon=False)
    fig.savefig(dest, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def service(dest):
    arms = {
        "base": ("Untouched Base, BF16", "#475968"),
        "preference-12031-2048-q8": ("Preference 2,048, int8", "#aa482d"),
    }
    policies = {
        "thinking": ("Original allowance", "o"),
        "thinking-long": ("1,024 tokens", "D"),
        "thinking-queued": ("Original allowance, queued", "^"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.5), sharex=True, sharey=True)
    fig.subplots_adjust(bottom=0.32, left=0.09, right=0.98, top=0.88, wspace=0.12)
    for name, (model, color) in arms.items():
        for protocol, (label, marker) in policies.items():
            score = read(
                OUT / "scores/development" / protocol / "batch-8" / (name + ".json")
            )
            content = read(OUT / "content/development" / protocol / (name + ".json"))
            families = content["by_family"].values()
            if len(families) != 7 or any(f["n"] != 32 for f in families):
                raise ValueError("Incomplete seven-family service result")
            for ax, key in zip(axes, ("strict", "visible_content_screen"), strict=True):
                ax.scatter(
                    score["seconds"],
                    sum(f[key] for f in families),
                    marker=marker,
                    color=color,
                    s=50,
                    zorder=3,
                )
    for ax, title in zip(
        axes, ("Completed exact answers", "Visible content screen"), strict=True
    ):
        ax.set_title(title, loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_xlabel("Service seconds per 224 requests")
        ax.set_ylim(0, 135)
    axes[0].set_ylabel("Passing requests out of 224")
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker="s", ls="", color=color, label=label)
        for label, color in arms.values()
    ]
    handles.extend(
        Line2D(
            [],
            [],
            marker=marker,
            ls="",
            color="#505050",
            markerfacecolor="none",
            label=label,
        )
        for label, marker in policies.values()
    )
    fig.legend(handles=handles, loc="lower center", ncols=3, frameon=False, fontsize=8)
    fig.savefig(dest, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def delivered_answers(dest):
    student = "preference-12031-2048-q8"
    fig, (jobs, tools) = plt.subplots(
        1, 2, figsize=(10.6, 3.45), width_ratios=(1.22, 1), layout="constrained"
    )
    arms = (
        ("base", "thinking", "Base"),
        ("base", "thinking-reserve", "Base, reserve"),
        (student, "thinking", "Student"),
        (student, "thinking-reserve", "Student, reserve"),
    )
    exact, screen, labels = [], [], []
    for arm, protocol, label in arms:
        score = read(
            OUT / "scores/development" / protocol / "batch-8" / (arm + ".json")
        )
        measure = read(OUT / "content/development" / protocol / (arm + ".json"))
        flags = {r["id"]: r["screen"] for r in measure["rows"]}
        if len(score["rows"]) != 224:
            raise ValueError("Incomplete development workload")
        exact.append(sum(r["primary"] for r in score["rows"]))
        screen.append(
            sum(
                flags[r["id"]] if r["id"] in flags else r["strict_checker"]
                for r in score["rows"]
            )
        )
        labels.append(f"{label} ({score['seconds']:.0f} s)")
    y = np.arange(len(labels))
    for offset, values, color, label in (
        (-0.18, exact, "#165670", "Completed exact"),
        (0.18, screen, "#b15d30", "Visible content screen"),
    ):
        bars = jobs.barh(y + offset, values, 0.32, color=color, label=label)
        jobs.bar_label(bars, padding=2, fontsize=8)
    jobs.set(
        yticks=y,
        yticklabels=labels,
        xlim=(0, 128),
        xlabel="Answers out of 224",
        title="Reserving 64 tokens for an answer",
    )
    jobs.invert_yaxis()
    jobs.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.43),
        ncols=2,
        frameon=False,
        fontsize=8,
    )

    paths = OUT / "finance-interventions"
    reports = [read(paths / (arm + ".json"))["summary"] for arm in ("base", student)]
    executable = read(paths / "public-calculator.json")
    solver = executable["summary"]
    copied_wrong = sum(
        Fraction(r["recomputed"]) == Fraction(r["echo"])
        for r in executable["rows"]
        if r["condition"] == "wrong-return"
    )
    condition = (
        ("correct-return", "completed_correct", "True return: supported", "#165670"),
        ("wrong-return", "completed_correct", "False return: supported", "#519686"),
        ("wrong-return", "wrong_value", "False return: copied", "#b15d30"),
    )
    for i, (name, key, label, color) in enumerate(condition):
        values = [r[name][key] for r in reports] + [
            solver[name]["recomputed_correct"]
            if key == "completed_correct"
            else copied_wrong
        ]
        bars = tools.barh(
            np.arange(3) + (i - 1) * 0.23, values, 0.21, color=color, label=label
        )
        tools.bar_label(bars, padding=2, fontsize=8)
    tools.set(
        yticks=np.arange(3),
        yticklabels=["Base", "Student", "Execute program"],
        xlim=(0, 32),
        xlabel="Independent reports out of 28",
        title="Supplying a checked or inflated return",
    )
    tools.invert_yaxis()
    tools.legend(
        loc="lower center", bbox_to_anchor=(0.5, -0.48), frameon=False, fontsize=8
    )
    for ax in (jobs, tools):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=8)
        ax.title.set_fontsize(10)
    fig.savefig(
        dest,
        bbox_inches="tight",
        pad_inches=0.08,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def independent_visits(dest):
    colors = {
        "Base": "#59646b",
        "First supervised": "#35807c",
        "Second supervised": "#35807c",
        "Average": "#9b4a16",
        "Preference": "#433e81",
    }
    scores = OUT / "scores/development/thinking/batch-8"
    comparison = OUT / "comparison/development/thinking"
    fig, (speed, effect) = plt.subplots(
        1, 2, figsize=(10.2, 3.2), width_ratios=(1.05, 1.22), layout="constrained"
    )
    offsets = {
        "Base": (-9, 9),
        "First supervised": (3, -15),
        "Second supervised": (7, -3),
        "Average": (-4, 8),
        "Preference": (8, 3),
    }
    readers = [
        ("base", "Base"),
        ("seed-12031-3072-q8", "First supervised"),
        ("seed-28019-3072-q8", "Second supervised"),
        ("average-seed-3072-q8", "Average"),
        ("preference-12031-2048-q8", "Preference"),
    ]
    for arm, label in readers:
        report = read(scores / (arm + ".json"))
        n = sum(row["primary"] for row in report["rows"])
        speed.scatter(report["seconds"], n, c=colors[label], s=37, zorder=3)
        speed.annotate(
            label,
            (report["seconds"], n),
            xytext=offsets[label],
            textcoords="offset points",
            ha="right" if label == "Base" else "left",
            fontsize=8,
        )
    speed.set(
        xlim=(78, 297),
        ylim=(12, 106),
        xlabel="Batch service time (seconds)",
        ylabel="Completed exact answers out of 224",
        title="One deployed reader",
    )
    rows = [
        ("distilled-12031-4096-q8", "Distilled, first seed"),
        ("distilled-28019-4096-q8", "Distilled, second seed"),
        ("preference-12031-2048-q8", "Preference, first seed"),
    ]
    secondary = "preference-28019-2048-q8"
    if (comparison / (secondary + "-vs-" + secondary + "-once.json")).exists():
        rows.append((secondary, "Preference, second seed"))
    effect.axvline(0, color="0.45", linewidth=0.8)
    for i, (arm, name) in enumerate(rows):
        values = read(comparison / (arm + "-vs-" + arm + "-once.json"))["primary"]
        point = 100 * values["macro_gain"]
        lo, hi = [100 * x for x in values["interval"]]
        effect.errorbar(
            point,
            i,
            xerr=[[point - lo], [hi - point]],
            fmt="o",
            capsize=3,
            color="#35807c" if arm.startswith("distilled") else "#433e81",
        )
    effect.set(
        yticks=range(len(rows)),
        yticklabels=[name for _, name in rows],
        xlabel="Gain from second visit (percentage points)",
        title="Changing computation at fixed weights",
    )
    effect.set_ylim(len(rows) - 0.45, -0.65)
    for ax in (speed, effect):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", linewidth=0.4, color="0.86")
        ax.set_axisbelow(True)
    fig.savefig(
        dest,
        bbox_inches="tight",
        pad_inches=0.08,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def practical_readers(dest):
    actors = (
        ("base", "Untouched Base · BF16"),
        ("base-q8", "Untouched Base · 8 bit"),
        ("instruct-q4", "Stock instruction · 4 bit"),
        ("average-seed-3072-q8", "Supervised average · 8 bit"),
        ("preference-12031-2048-q8", "Preference reader · 8 bit"),
        ("revision-contrast-12031-2048-q8", "Verified-answer fit · 8 bit"),
    )
    fig, (counts, timing) = plt.subplots(
        1, 2, figsize=(8.4, 3.55), sharey=True, gridspec_kw={"width_ratios": [2.45, 1]}
    )
    fig.subplots_adjust(left=0.24, right=0.98, top=0.84, bottom=0.25, wspace=0.09)
    reference = None
    for i, (name, label) in enumerate(actors):
        r = read(OUT / "scores/development/thinking/batch-8" / (name + ".json"))
        ids = [v["id"] for v in r["rows"]]
        if reference is None:
            reference = ids
        if (
            len(set(ids)) != 224
            or ids != reference
            or any(v["primary"] and v["capped"] for v in r["rows"])
        ):
            raise ValueError("Mismatched workload or unfinished primary success")
        correct = sum(v["primary"] for v in r["rows"])
        capped = sum(v["capped"] for v in r["rows"])
        left = 0
        for amount, color, group in (
            (correct, "#22665c", "Correct"),
            (224 - correct - capped, "#a7c4c0", "Other finished"),
            (capped, "#e7c9a2", "Capped"),
        ):
            counts.barh(
                i,
                amount,
                left=left,
                color=color,
                height=0.62,
                label=group if i == 0 else None,
            )
            if amount >= 16:
                counts.text(
                    left + amount / 2,
                    i,
                    str(amount),
                    ha="center",
                    va="center",
                    size=8,
                    color="white" if group == "Correct" else "#221e1c",
                )
            left += amount
        seconds = r["seconds"]
        timing.plot([0, seconds], [i, i], color="#74628e", lw=1.6)
        timing.scatter(seconds, i, s=24, color="#514366")
        timing.annotate(
            f"{seconds:.0f}",
            (seconds, i),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
        )
    y = np.arange(len(actors))
    counts.set(
        yticks=y,
        yticklabels=[label for _, label in actors],
        xlim=(0, 224),
        xticks=[0, 56, 112, 168, 224],
        xlabel="Requests",
    )
    counts.invert_yaxis()
    timing.set(xlim=(0, 335), xticks=[0, 100, 200, 300], xlabel="Seconds")
    counts.set_title(
        "Free generation at the original allowance", fontsize=11, loc="left"
    )
    timing.set_title("Workload time", fontsize=11, loc="left")
    counts.legend(
        loc="upper left",
        bbox_to_anchor=(0, -0.24),
        frameon=False,
        ncol=3,
        fontsize=8,
        borderaxespad=0,
    )
    for ax in (counts, timing):
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=9)
    fig.savefig(
        dest,
        bbox_inches="tight",
        pad_inches=0.08,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def grounded_objectives(dest):
    r = read(OUT / "grounded-work/outcomes-512-thinking.json")
    patterns = r["family_patterns"]
    names = [
        "commonsense",
        "deduction",
        "financial-reports",
        "grade-school-math",
        "instruction-following",
        "science",
        "story-comprehension",
    ]
    labels = [
        "Commonsense",
        "Deduction",
        "Financial reports",
        "School math",
        "Instructions",
        "Science",
        "Stories",
    ]
    colors = ["#ad592d", "#597e96", "#2a7454"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 3.55), layout="constrained")
    for idx, (legend, offset) in enumerate(
        zip(
            ("Full work", "Answer only", "Grounded work"), (-0.17, 0, 0.17), strict=True
        )
    ):
        counts = [
            sum(n for k, n in patterns[f].items() if k[idx] == "1") for f in names
        ]
        left.scatter(
            counts,
            np.arange(len(names)) + offset,
            label=legend,
            color=colors[idx],
            s=34,
            marker=("o", "s", "D")[idx],
        )
    left.set(
        yticks=range(len(labels)),
        yticklabels=labels,
        xlim=(-1, 33),
        xticks=range(0, 33, 8),
        xlabel="Exact answers out of 32",
    )
    left.invert_yaxis()
    left.legend(
        fontsize=7,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.18),
        ncol=3,
        frameon=False,
        columnspacing=0.8,
    )
    kinds = ["11", "10", "01", "00"]
    descriptions = ["Both correct", "Full only", "Answer control only", "Both wrong"]
    total = r["summary"]["patterns"]
    for j, state in enumerate(kinds):
        good = total.get(state + "1", 0)
        bad = total.get(state + "0", 0)
        right.barh(j, good + bad, color="#e0e5e2", height=0.56)
        right.barh(j, good, color=colors[2], height=0.56)
        right.text(good + bad + 1, j, f"{good}/{good + bad}", va="center", fontsize=8)
    right.set(
        yticks=range(4),
        yticklabels=descriptions,
        xlabel="Requests",
        xlim=(0, 1.23 * max(sum(total.get(k + x, 0) for x in "01") for k in kinds)),
    )
    right.invert_yaxis()
    left.set_title("Exact delivery by domain", fontsize=11, loc="left")
    right.set_title(
        "Grounded answers by control outcome", fontsize=10, loc="left"
    )
    for ax in (left, right):
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=0.18)
        ax.set_axisbelow(True)
    fig.savefig(dest, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    if args.arm == "grounded-512-objectives":
        grounded_objectives(args.dest)
    elif args.arm == "trajectory-512-objectives":
        plot(
            "trajectory-full-12031-512-q8",
            args.dest,
            control="trajectory-answer-12031-512-q8",
            reference_label="Answer only",
            model_label="Work and answer",
        )
    elif args.arm == "preference-seeds":
        preference_seeds(args.dest)
    elif args.arm == "exhibit-grounding":
        exhibit_grounding(args.dest)
    elif args.arm == "practical":
        practical_readers(args.dest)
    elif args.arm == "independent":
        independent_visits(args.dest)
    elif args.arm == "delivery":
        delivered_answers(args.dest)
    elif args.arm == "service":
        service(args.dest)
    elif args.arm == "allowance":
        allowance(args.dest)
    elif args.arm == "trajectory":
        trajectory(args.dest)
    else:
        plot(args.arm, args.dest)
