"""Plot source-paired calendar interventions and ordinary answer rescues from native replies."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from loopqwen.io import read
from scripts.generalist_clearance_return import DEST as RETURNS
from scripts.generalist_clearance_return import READERS
from scripts.generalist_service_retry import ARMS, DEST


def label(arm):
    if arm == "base":
        return "Untouched Base"
    _, mode, order, _, _ = arm.split("-")
    return f"{mode.title()} · {order}"


def main():
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 3.7), layout="constrained")
    found = 0
    for i, arm in enumerate(READERS):
        file = RETURNS / (arm + ".json")
        if not file.exists():
            continue
        r = read(file)
        for j, (name, desc, color, marker) in enumerate(
            (
                ("verified_vs_unaided", "Correct cutoff − unaided", "#176476", "o"),
                ("donor_vs_verified", "Other edition − correct cutoff", "#9b5132", "s"),
            )
        ):
            c = r["contrasts"][name]
            if "gain" not in c:
                continue
            found += 1
            v = 100 * c["gain"]
            lo, hi = [100 * x for x in c["paired_interval"]]
            y = i + (0.14 if j else -0.14)
            left.errorbar(
                v,
                y,
                xerr=[[v - lo], [hi - v]],
                fmt=marker,
                color=color,
                capsize=2.5,
                label=desc if i == 0 else None,
                markersize=4,
            )
    if not found:
        raise ValueError("No completed calendar source pairs")
    left.axvline(0, color=".65", lw=0.8, zorder=0)
    left.set(
        yticks=list(range(len(READERS))),
        yticklabels=[label(a) for a in READERS],
        ylim=(len(READERS) - 0.5, -0.5),
        xlabel="Change in correct decisions (percentage points)",
        title="Supplying a cutoff to the same reader",
    )
    left.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, fontsize=7
    )
    ylabels = []
    for arm in ARMS:
        file = DEST / (arm + ".json")
        if not file.exists():
            continue
        r = read(file)
        for rule, short in (("always_retry", "sample"), ("checked", "check")):
            c = r["policies"][rule]["vs_first"]["content"]
            y = len(ylabels)
            ylabels.append(f"{label(arm)} · {short}")
            right.barh(
                y,
                -c["spoils"],
                color="#ac623f",
                height=0.55,
                label="Spoiled" if y == 0 else None,
            )
            right.barh(
                y,
                c["rescues"],
                color="#206f77",
                height=0.55,
                label="Rescued" if y == 0 else None,
            )
    if not ylabels:
        raise ValueError("No complete second-attempt panel")
    right.axvline(0, color=".4", lw=0.7)
    right.set(
        yticks=list(range(len(ylabels))),
        yticklabels=ylabels,
        ylim=(len(ylabels) - 0.5, -0.5),
        xlabel="Requests out of 224",
        title="Replacing a greedy answer",
    )
    right.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):g}"))
    right.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        frameon=False,
        fontsize=7,
    )
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.title.set_fontsize(10)
        ax.xaxis.label.set_size(8)
    fig.savefig(
        Path("paper/generalist/service-interventions.pdf"),
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
