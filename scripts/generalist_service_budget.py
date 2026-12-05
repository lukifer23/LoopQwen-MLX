"""Run the two predeclared interventions at fixed questions and score finished service jobs."""

import argparse
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import PARENT, paired
from scripts.generalist_campaign import commands
from scripts.generalist_material import ROOT
from scripts.generalist_service_forks import FOLDER, PUBLIC, SPLIT, WORLDS, score

DESIGN = ROOT / "service-delivery-budget.md"
ENROLL = ROOT / "service-delivery-budget.json"
LIMIT = ("generalist-service-delivery-budget", 450)
DEST = FOLDER / "service-budget"


def enroll():
    from scripts.generalist_answer_reserve import RESERVED
    from scripts.generalist_fit import RELEASE

    if RESERVED != 64:
        raise ValueError("Different answer reservation")
    save(
        ENROLL,
        dict(
            design=digest(DESIGN),
            public=digest(PUBLIC),
            worlds=digest(WORLDS),
            reserve=RESERVED,
            release=digest(RELEASE / (PARENT.removesuffix("-q8") + ".safetensors")),
            comparators=digest(FOLDER / "service-fork-controls.json"),
        ),
    )


def run():
    if read(ENROLL)["comparators"] != digest(FOLDER / "service-fork-controls.json"):
        raise ValueError("Short allowance changed")
    dispatch, _ = commands(
        Path("outputs/generalist-service-budget"), DEST / "commands.json"
    )
    records = {}
    incomplete = {}
    for protocol in ("thinking", "thinking-reserve", "thinking-long"):
        for arm in ("base", PARENT):
            path = (
                FOLDER / "service-forks" if protocol == "thinking" else DEST / protocol
            ) / (arm + ".json")
            if protocol != "thinking":
                try:
                    dispatch("evaluate", arm, SPLIT, "--protocol", protocol)
                    score(arm, protocol)
                except RuntimeError as exc:
                    incomplete[f"{protocol}/{arm}"] = str(exc)
                    continue
            d = read(path)
            records[(protocol, arm)] = d
    result = {}
    for (protocol, arm), d in records.items():
        original = records[("thinking", arm)]
        other = records.get((protocol, "base"))
        subset = [
            q
            for q, r in records[("thinking", "base")]["rows"].items()
            if not r["capped"]
        ]
        result[f"{protocol}/{arm}"] = dict(
            exact=sum(r["correct"] for r in d["rows"].values()),
            capped=sum(r["capped"] for r in d["rows"].values()),
            complete=sum(d["complete"].values()),
            groups=len(d["complete"]),
            seconds=d["seconds"],
            subset=len(subset),
            correct_on_original_base_finished=sum(
                d["rows"][q]["correct"] for q in subset
            ),
            same_reader=paired(d["complete"], original["complete"]),
            vs_base=paired(d["complete"], other["complete"]) if other else None,
        )
    save(
        DEST / "result.json",
        dict(pin=digest(ENROLL), conditions=result, incomplete=incomplete),
    )
    print(result, flush=True)
    if incomplete:
        raise RuntimeError(incomplete)


def figure():
    import numpy as np
    from matplotlib import pyplot as plt

    result = read(DEST / "result.json")
    if result["incomplete"] or result["pin"] != digest(ENROLL):
        raise ValueError("Incomplete or mismatched intervention")
    conditions = ("thinking", "thinking-reserve", "thinking-long")
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.8), constrained_layout=True)
    for j, (arm, label, color) in enumerate(
        (
            ("base", "Untouched Base", "#365c80"),
            (PARENT, "Preference reader", "#3f775b"),
        )
    ):
        rows = [result["conditions"][f"{policy}/{arm}"] for policy in conditions]
        for ax, field in zip(axes, ("complete", "seconds"), strict=True):
            values = [r[field] for r in rows]
            bars = ax.bar(
                np.arange(3) + (j - 0.5) * 0.38, values, 0.36, color=color, label=label
            )
            ax.bar_label(
                bars, fmt="%d" if field == "complete" else "%.1f", padding=2, fontsize=8
            )
    for ax, label, limit in zip(
        axes,
        ("Complete groups (out of 24)", "Native seconds for 96 requests"),
        (25, 98),
        strict=True,
    ):
        ax.set_xticks(
            [0, 1, 2], ["192 tokens", "192 with\nreservation", "1,024 tokens"]
        )
        ax.set(ylabel=label, ylim=(0, limit))
        ax.spines[["right", "top"]].set_visible(False)
    axes[1].legend(frameon=False, loc="upper left", fontsize=8)
    path = Path("paper/generalist/service-allowances.pdf")
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(path, digest(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("enroll", "run", "figure"))
    action = p.parse_args().action
    if action == "enroll":
        enroll()
    elif action == "run":
        run()
        figure()
    else:
        figure()
