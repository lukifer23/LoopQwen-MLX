"""Count which source-level successes survive averaging trained updates."""

import argparse
from collections import Counter, defaultdict

from loopqwen.io import digest, read, save
from scripts.generalist_material import OUT
from scripts.generalist_weight_average import HORIZONS, names


def summarize(stage):
    parents, tag = names(stage)
    arms = [n + "-q8" for n in (*parents, tag)]
    runs = []
    inputs = {}
    for arm in arms:
        path = OUT / "scores/development/thinking/batch-8" / (arm + ".json")
        inputs[str(path)] = digest(path)
        rows = read(path)["rows"]
        if len(rows) != len({r["group"] for r in rows}) or len(rows) != 224:
            raise ValueError("One enrolled request per source is required")
        runs.append(rows)
    counts = defaultdict(Counter)
    examples = []
    for left, right, avg in zip(*runs, strict=True):
        if any(
            (row["id"], row["group"], row["family"])
            != (avg["id"], avg["group"], avg["family"])
            for row in (left, right)
        ):
            raise ValueError("Parent and merged requests differ")
        cell = "".join("1" if r["primary"] else "0" for r in (left, right, avg))
        counts[avg["family"]][cell] += 1
        counts["all"][cell] += 1
        if cell in ("001", "110"):
            examples.append({"id": avg["id"], "cell": cell})
    save(
        OUT / "weight-average" / (tag + "-sources.json"),
        {
            "arms": arms,
            "scorer": "Registered completed exact delivery",
            "inputs": inputs,
            "cells": "Each three-digit key gives correctness in the order first parent, second parent, averaged model.",
            "by_family": counts,
            "neither_parent_to_correct_or_both_correct_to_wrong": examples,
        },
    )
    print(tag, counts["all"], counts["grade-school-math"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=HORIZONS)
    summarize(cli.parse_args().stage)
