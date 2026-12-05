"""Review all strict passes and misses for actual completed direct-template instructions."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, OUT, ROOT

ARMS = ("base", "preference-12031-2048-q8", "strong-q4")
LABELS = ROOT / "direct-instruction-delivery.json"
DESIGN = ROOT / "direct-instruction-delivery.md"


def collect(arms=ARMS, protocol="native-direct"):
    cohort = DATA / "development.json"
    enrolled = read(ROOT / "panels.json")["splits"]["development"]["sha256"]
    if digest(cohort) != enrolled:
        raise ValueError("Changed development cohort")
    panel = {r["id"]: r for r in read(cohort) if r["family"] == "instruction-following"}
    if len(panel) != 32:
        raise ValueError("Incomplete enrolled instruction panel")
    packet = defaultdict(dict)
    assignments = {}
    inputs = {}
    for arm in arms:
        scores = OUT / "scores/development" / protocol / "batch-8" / (arm + ".json")
        strict = {r["id"]: r["primary"] for r in read(scores)["rows"]}
        inputs[str(scores)] = digest(scores)
        per = {}
        folder = OUT / "generation/development" / protocol / "batch-8" / arm
        for f in sorted(folder.glob("*.json")):
            batch = read(f)
            if (
                batch["identity"]["cohort"] != enrolled
                or batch["identity"]["protocol"] != protocol
                or protocol == "native-direct"
                and batch["identity"]["prompt_ids_sha256"]
                != "99ea243bc7bc2016179900f3a5791abf5455b73e02b7071d9c24c78d29e57c41"
            ):
                raise ValueError("Different common prompts")
            for r in batch["rows"]:
                key = r["id"]
                if key not in panel:
                    continue
                if protocol.startswith("thinking") and r["prompt_tokens"] != len(
                    panel[key]["prompt_ids"]
                ):
                    raise ValueError("Different thinking prefix")
                inputs[str(f)] = digest(f)
                rid = None
                if not r["capped"] and r["visible"].strip():
                    rid = hashlib.sha256(
                        (key + "\0" + r["visible"]).encode()
                    ).hexdigest()[:16]
                    if packet[key].setdefault(rid, r["visible"]) != r["visible"]:
                        raise ValueError("Response hash collision")
                if key in per:
                    raise ValueError("Repeated instruction")
                per[key] = {"key": rid, "capped": r["capped"], "strict": strict[key]}
        if per.keys() != panel.keys():
            raise ValueError("Missing instructions")
        assignments[arm] = per
    items = [
        {
            "request": k,
            "prompt": panel[k]["prompt"],
            "replies": dict(sorted(packet[k].items())),
        }
        for k in sorted(panel)
    ]
    return items, assignments, inputs


def summarize(items, assignments, review, comparisons):
    if review.keys() != {k for row in items for k in row["replies"]}:
        raise ValueError("Review must label every unique completed reply")
    counts = {}
    effects = {}
    for arm, rows in assignments.items():
        c = Counter()
        for r in rows.values():
            v = (
                review[r["key"]]["grade"]
                if r["key"]
                else "unfinished"
                if r["capped"]
                else "empty"
            )
            if v not in (
                "complete",
                "partial",
                "absent",
                "indeterminate",
                "unfinished",
                "empty",
            ):
                raise ValueError(v)
            r["grade"] = v
            c[v] += 1
            c["strict"] += r["strict"]
            c["strict_and_complete"] += r["strict"] and v == "complete"
        counts[arm] = c
    for arm, control in comparisons:
        result = {}
        for criteria in (("complete",), ("complete", "partial")):
            d = np.array(
                [
                    int(assignments[arm][k]["grade"] in criteria)
                    - int(assignments[control][k]["grade"] in criteria)
                    for k in sorted(assignments[arm])
                ]
            )
            result["+".join(criteria)] = {
                "rescues": int(sum(d > 0)),
                "spoils": int(sum(d < 0)),
                "difference": float(d.mean()),
                "paired_interval": np.quantile(
                    np.random.default_rng(43321).choice(d, (20000, len(d))).mean(1),
                    [0.025, 0.975],
                ).tolist(),
            }
        effects[arm + "-vs-" + control] = result
    return counts, effects


def run():
    items, assignments, inputs = collect()
    comparisons = [(ARMS[1], ARMS[0]), (ARMS[2], ARMS[0]), (ARMS[2], ARMS[1])]
    counts, effects = summarize(items, assignments, read(LABELS), comparisons)
    save(
        OUT / "practical-direct/instruction-delivery.json",
        {
            "design": digest(DESIGN),
            "review": digest(LABELS),
            "counts": counts,
            "effects": effects,
            "assignments": assignments,
            "inputs": inputs,
        },
    )
    print(counts, effects)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("items", "report"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=32)
    a = p.parse_args()
    if a.action == "report":
        run()
    else:
        items, _, _ = collect()
        for i, r in enumerate(items[a.start : a.start + a.count], a.start):
            print(i, r["prompt"])
            for k, text in r["replies"].items():
                print(k, json.dumps(text, ensure_ascii=False))
