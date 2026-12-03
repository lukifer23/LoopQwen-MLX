"""Reproduce a review of completed numeric answers credited by last-number extraction."""

import hashlib
from collections import Counter

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, OUT, ROOT

BASE = "base"
DIST = "distilled-12031-4096-q8"
PREF = "preference-12031-2048-q8"
ARMS = [
    BASE,
    "seed-12031-3072-q8",
    "seed-28019-3072-q8",
    DIST,
    DIST + "-once",
    PREF,
    PREF + "-once",
]


def packet():
    panel = {r["id"]: r for r in read(DATA / "development.json")}
    examples = {}
    credited = {}
    signs = {}
    inputs = {}
    for arm in ARMS:
        protocols = (
            ("thinking", "thinking-long")
            if arm in (BASE, DIST, PREF)
            else ("thinking",)
        )
        for protocol in protocols:
            label = f"{protocol}/{arm}"
            score = OUT / "scores/development" / protocol / "batch-8" / (arm + ".json")
            inputs[str(score)] = digest(score)
            verdict = {r["id"]: r["primary"] for r in read(score)["rows"]}
            if set(verdict) != set(panel):
                raise ValueError("Partial numeric audit")
            signs[label] = verdict
            subset = {}
            for p in sorted(
                (OUT / "generation/development" / protocol / "batch-8" / arm).glob(
                    "*.json"
                )
            ):
                inputs[str(p)] = digest(p)
                for r in read(p)["rows"]:
                    q = panel[r["id"]]
                    if q["grader"] != "number" or not verdict[r["id"]]:
                        continue
                    text = r["visible"]
                    key = hashlib.sha256((r["id"] + "\n" + text).encode()).hexdigest()[
                        :18
                    ]
                    example = {
                        "id": r["id"],
                        "family": q["family"],
                        "prompt": q["prompt"],
                        "reference": q["gold"],
                        "visible": text,
                    }
                    if key in examples and examples[key] != example:
                        raise ValueError("Review hash collision")
                    examples[key] = example
                    subset[r["id"]] = key
            credited[label] = subset
    return examples, credited, signs, inputs, panel


def audit():
    examples, credited, signs, inputs, panel = packet()
    judgments = read(ROOT / "numeric-review.json")
    if set(judgments["decisions"]) != set(examples):
        raise ValueError("Manual review does not cover exactly these delivered answers")
    groups = {}
    for key, sub in credited.items():
        total = sum(signs[key].values())
        wrong = []
        for i, code in sub.items():
            if not judgments["decisions"][code]:
                signs[key][i] = False
                wrong.append(i)
        groups[key] = {
            "credited_numeric": len(sub),
            "explicit_correct_numeric": len(sub) - len(wrong),
            "registered_overall": total,
            "revised_overall": total - len(wrong),
            "excluded_ids": wrong,
        }
    diff = {}
    families = sorted({r["family"] for r in panel.values()})
    for arm in (DIST, PREF):
        a, b = [signs["thinking/" + name] for name in (arm, arm + "-once")]
        rng = np.random.default_rng(60279)
        boots = []
        changes = Counter()
        for family in families:
            ids = sorted(i for i in panel if panel[i]["family"] == family)
            xs = np.array([int(a[i]) - int(b[i]) for i in ids])
            changes.update(xs.tolist())
            boots.append(rng.choice(xs, (12000, len(xs))).mean(axis=1))
        diff[arm] = {
            "rescued": changes[1],
            "spoiled": changes[-1],
            "gain": (changes[1] - changes[-1]) / len(panel),
            "paired_95pct": np.quantile(
                np.mean(boots, axis=0), [0.025, 0.975]
            ).tolist(),
        }
    save(
        OUT / "numeric-review.json",
        {
            "inputs": inputs,
            "annotation_sha256": digest(ROOT / "numeric-review.json"),
            "answers": examples,
            "by_configuration": groups,
            "repeated_minus_single_visit": diff,
            "scope": judgments["scope"],
        },
    )
    print(
        len(examples),
        [(k, v["registered_overall"], v["revised_overall"]) for k, v in groups.items()],
        diff,
    )


if __name__ == "__main__":
    audit()
