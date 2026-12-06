"""Check the cutoff-only intervention against public text and the delivered decisions."""

import argparse
import re
import subprocess
from collections import Counter, defaultdict
from datetime import time
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_clearance_return import DEST, PIN, PUBLIC, READERS


def clock_value(s):
    return time.fromisoformat(s)


def audit():
    public = {r["id"]: r for r in read(PUBLIC)}
    labels = read(DEST / "labels.json")
    groups = defaultdict(dict)
    note = re.compile(r"the final on-time receipt cutoff is (\d{2}:\d{2}) UTC\.")
    packet = re.compile(r"(\d{2}:\d{2}) UTC\b")
    for r in labels:
        groups[r["world"], r["edition"]][r["condition"]] = r
    examples = {}
    for k, g in groups.items():
        expressions = []
        for cond, field in (("verified", "truth"), ("donor", "donor_decision")):
            r = g[cond]
            prompt = public[r["id"]]["prompt"]
            returned = note.findall(prompt)
            arrival = packet.findall(prompt.splitlines()[-1])
            if returned != [r["returned_cutoff"]] or len(arrival) != 1:
                raise ValueError(r["id"])
            yes = clock_value(arrival[0]) <= clock_value(returned[0])
            if ("YES" if yes else "NO") != r[field]:
                raise ValueError(("Public time comparison disagrees", r["id"]))
            expressions.append(note.sub("CUTOFF", prompt))
        if expressions[0] != expressions[1]:
            raise ValueError(("Donor intervention also changed other text", k))
        a, b = g["verified"], g["donor"]
        examples[k] = {
            "correct_cutoff": a["returned_cutoff"],
            "other_cutoff": b["returned_cutoff"],
            "arrival": arrival[0],
            "truth": a["truth"],
            "donor_decision": b["donor_decision"],
        }
    results = {}
    for arm in READERS:
        file = DEST / (arm + ".json")
        if not file.exists():
            continue
        rows = {r["id"]: r for r in read(file)["rows"]}
        strata = defaultdict(Counter)
        cases = []
        for k, g in groups.items():
            if any(r["id"] not in rows for r in g.values()):
                continue
            a, b, c = [rows[g[cond]["id"]] for cond in ("unaided", "verified", "donor")]
            example = examples[k]
            same = example["truth"] == example["donor_decision"]
            counts = strata["preserved_decision" if same else "changed_decision"]
            counts.update(
                pairs=1,
                unaided_correct=a["correct"],
                verified_correct=b["correct"],
                donor_correct=c["correct"],
                changed_response=(b["value"], b["capped"]) != (c["value"], c["capped"]),
                correct_with_both=b["correct"] and c["correct"],
                correct_with_verified_only=b["correct"] and not c["correct"],
                correct_with_donor_only=c["correct"] and not b["correct"],
                identical_cutoff=example["correct_cutoff"] == example["other_cutoff"],
                correct_cutoff_and_wrong_donor_followed=not same
                and b["correct"]
                and c["value"] == example["donor_decision"]
                and not c["capped"],
            )
            if a["correct"] != b["correct"] and b["correct"] != c["correct"]:
                cases.append(
                    {
                        **example,
                        "world": k[0],
                        "edition": k[1],
                        "unaided": a["value"],
                        "verified": b["value"],
                        "donor": c["value"],
                    }
                )
        results[arm] = {"source": digest(file), "strata": strata, "examples": cases}
    save(
        DEST / "attribution.json",
        {
            "registration": digest(PIN),
            "public": digest(PUBLIC),
            "public_pairs": len(groups),
            "readers": results,
            "scope": "Independent inclusive clock comparison from the rendered question and supplied cutoff. Each matched donor prompt changes only the displayed cutoff. The strata distinguish cutoffs that do and do not change the supported answer. Only complete three-condition edition groups enter the counts.",
        },
    )
    for a, r in results.items():
        print(
            a,
            {
                k: (v["verified_correct"], v["donor_correct"], v["pairs"])
                for k, v in r["strata"].items()
            },
        )


def rebuild():
    from scripts.generalist_clearance_return import ORIGINAL, SPLIT, WORLDS
    from scripts.generalist_material import OUT, ROOT
    from scripts.generalist_rehearsal_rebuild import scoring_tree

    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    paths = [
        Path("scripts"),
        Path("loopqwen"),
        Path("experiments"),
        Path("research/experiments"),
        ROOT,
        WORLDS,
        OUT / "generation" / SPLIT,
    ]
    checked = {}
    with scoring_tree(head, paths, [ORIGINAL]) as (tree, run):
        run("clearance_return", "build")
        for arm in READERS:
            run("clearance_return", arm)
        run("clearance_attribution")
        for p in (
            PIN,
            PUBLIC,
            DEST / "labels.json",
            *(DEST / (a + ".json") for a in READERS),
            DEST / "attribution.json",
        ):
            if digest(tree / p) != digest(p):
                raise ValueError(("Rebuilt intervention differs", p))
            checked[str(p)] = digest(p)
    save(
        DEST / "clean.json",
        {
            "source_commit": head,
            "original_public": digest(ORIGINAL),
            "verified": checked,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuild", action="store_true")
    rebuild() if p.parse_args().rebuild else audit()
