"""Measure source copying and repeated private working in fitted targets and free replies."""

import argparse
from collections import Counter, defaultdict

from loopqwen.io import digest, read, save
from scripts.generalist_delivery_fit import positions
from scripts.generalist_grounded_sources import copy_positions
from scripts.generalist_material import DATA, OUT
from scripts.generalist_operand_campaign import PARENT
from scripts.generalist_operand_data import ARMS, FOLDER, TRAIN
from scripts.generalist_stalls import CLOSE, trigger


def before_close(ids):
    return ids[: ids.index(CLOSE)] if CLOSE in ids else ids


def analyze(phase):
    training = defaultdict(Counter)
    for r in read(TRAIN):
        a = r["a"]
        x = before_close(a)
        selected = {i for i in positions(r) if i < len(x)}
        common = copy_positions(r["compact"], x)
        training[r["family"]].update(
            rows=1,
            with_thought_close=int(CLOSE in a),
            positions=len(x),
            copied_positions=len(common),
            selected_positions=len(selected),
            selected_copied=len(selected & common),
        )
    cohort = DATA / "development.json"
    prompts = {r["id"]: r for r in read(cohort)}
    arms = {}
    for arm in ("base", PARENT, *ARMS):
        raw = OUT / "generation/development" / phase / "batch-8" / arm
        files = sorted(raw.glob("*.json"))
        rows = [r for p in files for r in read(p)["rows"]]
        if len(rows) != 224:
            continue
        if {r["id"] for r in rows} != prompts.keys():
            raise ValueError(arm)
        counts = defaultdict(Counter)
        for r in rows:
            g = prompts[r["id"]]
            x = before_close(r["ids"])
            public = copy_positions(g["prompt_ids"], x)
            repeated = (
                trigger(
                    r["ids"],
                    max(1024, g["cap"]) if phase == "thinking-long" else g["cap"],
                )
                is not None
            )
            counts[r["family"]].update(
                requests=1,
                private_positions=len(x),
                copied_positions=len(public),
                majority_copied=int(bool(x) and len(public) > len(x) / 2),
                capped_and_majority_copied=int(
                    r["capped"] and bool(x) and len(public) > len(x) / 2
                ),
                repetition_trigger=int(repeated),
                capped_with_trigger=int(repeated and r["capped"]),
                capped=int(r["capped"]),
                capped_before_close=int(r["capped"] and CLOSE not in r["ids"]),
            )
        arms[arm] = {"families": counts, "raw": {str(p): digest(p) for p in files}}
    save(
        FOLDER / (phase + "-copy.json"),
        {
            "training": digest(TRAIN),
            "sources": digest(cohort),
            "training_by_family": training,
            "arms": arms,
            "scope": "Counts a token covered by an exact contiguous five-token match to the public prompt. For raw continuations the measured target region spans the entire continuation. Repetition uses the existing prefix-only eight-gram trigger. Copying a passage can support a correct response. This diagnostic measures behavior and cannot establish that copies in the corpus caused capped answers.",
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("thinking", "thinking-long"))
    analyze(cli.parse_args().phase)
