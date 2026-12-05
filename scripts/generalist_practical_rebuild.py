"""Regenerate all four practical publisher comparisons without weights or previous scores."""

import argparse
import json
import subprocess
import time
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts import generalist_publisher_contract as contract
from scripts import generalist_publisher_prompt_cross as crossing
from scripts.generalist_publisher_service import (
    DATA,
    OUT,
    PANEL,
    PARENT,
    ROOT,
    SCALAR,
    SPLIT,
    TRANSFER,
    score,
)
from scripts.generalist_rehearsal_rebuild import scoring_tree

LABELS = ROOT / "publisher-score-labels.json"


def export_labels():
    pin = read(ROOT / (SPLIT + ".json"))
    public = DATA / (SPLIT + ".json")
    if digest(public) != pin["sha256"]:
        raise ValueError("Different public enrollment")
    gold = {}
    for source in (PANEL, TRANSFER):
        if digest(source) != pin["worlds"][str(source)]:
            raise ValueError(source)
        for world in read(source)["worlds"]:
            for fork in world["forks"]:
                key = f"{world['id']}/{fork['edition']}/{fork['query']}"
                gold[key] = fork["gold"]
    rows = [
        {"id": r["id"], "group": r["group"], "gold": gold[r["id"]]}
        for r in read(public)
    ]
    save(LABELS, {"worlds": pin["worlds"], "cohort": pin["sha256"], "rows": rows})


def headline():
    labels = read(LABELS)
    original = read(ROOT / (SPLIT + ".json"))
    if (labels["worlds"], labels["cohort"]) != (original["worlds"], original["sha256"]):
        raise ValueError("Unrecognized source labels")
    rows = labels["rows"]
    gold = {r["id"]: r["gold"] for r in rows}
    if len(rows) != 128 or len(gold) != len(rows):
        raise ValueError("Incomplete source labels")
    summary, complete = {}, {}
    for arm, split, direct in (
        (PARENT, SPLIT, False),
        ("strong-q4", SCALAR, True),
        *((arm, contract.SPLIT, True) for arm in contract.ARMS),
    ):
        pin = read(ROOT / (split + ".json"))
        result = score(
            arm,
            pin,
            rows,
            gold,
            service_split=split,
            service_protocol="native-direct" if direct else None,
            count_actions=True,
        )
        name = arm + "/" + split
        complete[name] = {
            (source, key)
            for source, outcomes in result["complete"].items()
            for key, correct in outcomes.items()
            if correct
        }
        summary[name] = {
            k: {
                field: v[field]
                for field in (
                    "complete",
                    "affected_correct",
                    "stable_correct",
                    "native_seconds",
                )
            }
            for k, v in result["counts"].items()
        }
    small = complete[PARENT + "/" + SPLIT]
    large = complete["strong-q4/" + contract.SPLIT]
    summary["paired_preferred_protocols"] = {
        "both_correct": len(small & large),
        "trained_only": len(small - large),
        "4b_only": len(large - small),
        "both_wrong": len(rows) // 4 - len(small | large),
    }
    print(json.dumps(summary, indent=2))


def main():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    inputs = {
        Path("loopqwen"),
        Path("scripts"),
        Path("experiments"),
        Path("research/experiments"),
        ROOT,
        TRANSFER,
    }
    cohorts = [DATA / (split + ".json") for split in (SPLIT, SCALAR, contract.SPLIT)]
    cohorts.append(PANEL)
    comparisons = [
        (OUT / SPLIT / "result.json", "publisher_service", ["report"]),
        (OUT / SCALAR / "result.json", "publisher_service", ["report", "--scalar"]),
        (crossing.FOLDER / "result.json", "publisher_prompt_cross", ["report"]),
        (OUT / contract.SPLIT / "result.json", "publisher_contract", ["report"]),
    ]
    expected = {}
    batch_paths = set()
    for path, _, _ in comparisons:
        record = read(path)
        conditions = record.get("arms", record.get("conditions"))
        for v in conditions.values():
            for name, sha in v["batches"].items():
                src = Path(name)
                if digest(src) != sha:
                    raise ValueError(src)
                batch_paths.add(src)
        expected[path] = record
    inputs.update(batch_paths)

    def fixed(value):
        if isinstance(value, dict):
            return {
                k: fixed(v) for k, v in value.items() if k != "cpu_delivery_seconds"
            }
        if isinstance(value, list):
            return [fixed(v) for v in value]
        return value

    started = time.monotonic()
    with scoring_tree(commit, sorted(inputs), cohorts) as (checkout, run):
        for path, script, args in comparisons:
            run(script, *args)
            if fixed(read(checkout / path)) != fixed(expected[path]):
                raise ValueError("Practical score or native cost differs: " + str(path))
    save(
        OUT / contract.SPLIT / "clean.json",
        {
            "commit": commit,
            "supplied": {str(p): digest(p) for p in cohorts},
            "checked": {str(p): digest(p) for p in expected},
            "distinct_batches": len(batch_paths),
            "distinct_answers": sum(len(read(p)["rows"]) for p in batch_paths),
            "elapsed": time.monotonic() - started,
            "scope": "Git archive of scoring source, frozen inputs and raw predictions. Regenerated each delivered answer, extraction sensitivity, complete group, paired comparison and native timing. CPU delivery timed independently.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--headline",
        action="store_true",
        help="Score the headline table from Git-tracked replies and independent labels.",
    )
    mode.add_argument(
        "--export-labels",
        action="store_true",
        help="Rebuild the compact scoring labels from the enrolled source worlds.",
    )
    args = parser.parse_args()
    if args.headline:
        headline()
    elif args.export_labels:
        export_labels()
    else:
        main()
