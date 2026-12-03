"""Measure what happens to each delivered decision across the two public table editions."""

import argparse
import time
from collections import Counter
from pathlib import Path

from loopqwen.exhibit_retrieval import public_lookup
from loopqwen.io import digest, read, save
from scripts.generalist_calculator_data import PANEL
from scripts.generalist_calculator_results import (
    ACTORS,
    FOLDER,
    correct,
    numeric,
    paired,
)


def analyze(arm):
    source = FOLDER / "exhibits" / (arm + ".json")
    scored = read(source)
    if scored["cohort"] != digest(PANEL):
        raise ValueError("Different exhibit editions")
    predictions = {r["id"]: r for r in scored["rows"]}
    if len(predictions) != 256 or len(scored["rows"]) != 256:
        raise ValueError("Need the 256 unique delivered replies")
    groups = {}
    counts = Counter()
    states = {"changed": Counter(), "stable": Counter()}
    lookups = 0
    lookup_seconds = 0.0
    for world in read(PANEL)["worlds"]:
        answers = []
        for fork in world["forks"]:
            key = f"{world['id']}/{fork['edition']}/{fork['query']}"
            row = predictions.pop(key)
            start = time.perf_counter()
            value = public_lookup(fork["prompt"])
            lookup_seconds += time.perf_counter() - start
            lookups += value is not None
            native = row["delivery"]["answer"]
            routed = native if value is None else value
            if row["gold"] != fork["gold"] or row["correct"] != correct(
                native, fork["gold"], fork["query"] == 0
            ):
                raise ValueError(key)
            answers.append(
                {
                    "id": key,
                    "native": native,
                    "routed": routed,
                    "lookup": value is not None,
                    "native_correct": row["correct"],
                    "routed_correct": correct(routed, fork["gold"], fork["query"] == 0),
                }
            )
        if [(f["edition"], f["query"]) for f in world["forks"]] != [
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
        ]:
            raise ValueError("Fork order changed")
        for offset, label in enumerate(("changed", "stable")):
            old, new = answers[offset::2]
            state = (
                ("correct" if old["native_correct"] else "wrong")
                + "_to_"
                + ("correct" if new["native_correct"] else "wrong")
            )
            states[label][state] += 1
            if (
                numeric(old["native"]) is not None
                and numeric(new["native"]) is not None
            ):
                counts[label + "_both_numeric"] += 1
                counts[label + "_same_number"] += numeric(old["native"]) == numeric(
                    new["native"]
                )
        groups[world["company"]] = {
            "id": world["id"],
            "answers": answers,
            "native_complete": all(a["native_correct"] for a in answers),
            "lookup_plus_native_complete": all(a["routed_correct"] for a in answers),
        }
    native = {k: g["native_complete"] for k, g in groups.items()}
    routed = {k: g["lookup_plus_native_complete"] for k, g in groups.items()}
    if predictions or len(groups) != 64 or native != scored["complete"]:
        raise ValueError("Missing company, fork, or inconsistent scoring")
    result = {
        "source": digest(source),
        "public_lookup_module": digest(Path("loopqwen/exhibit_retrieval.py")),
        "groups": groups,
        "worlds": len(groups),
        "states": states,
        "counts": counts,
        "lookup_answers": lookups,
        "native_complete": sum(native.values()),
        "lookup_plus_native_complete": sum(routed.values()),
        "effect": paired(routed, native),
        "lookup_seconds": lookup_seconds,
        "total_seconds": scored["service_plus_delivery_seconds"] + lookup_seconds,
        "scope": "Exploratory source-open replay. Checked the public prompt for a unique quoted cell and otherwise forwarded the delivered native reply. Charges all native decodes plus CPU lookup time. One group per company.",
    }
    save(FOLDER / "revision-errors" / (arm + ".json"), result)
    print(arm, states, counts, sum(native.values()), sum(routed.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ACTORS)
    analyze(parser.parse_args().arm)
