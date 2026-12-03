"""Verify a model-blind review of every completed strict instruction pass of the matched readers."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict

from loopqwen.io import digest, read, save
from scripts.generalist_grounded_outcomes import load_decisions
from scripts.generalist_material import DATA, OUT, ROOT

ARMS = (
    "trajectory-full-12031-512-q8",
    "trajectory-answer-12031-512-q8",
    "grounded-12031-512-q8",
)
LABELS = ROOT / "matched-instruction-review.json"


def enroll():
    q = {r["id"]: r for r in read(DATA / "development.json")}
    items = {}
    mapping = defaultdict(list)
    for arm in ARMS:
        rows, _ = load_decisions(arm, "thinking")
        for key, r in rows.items():
            if r["family"] != "instruction-following" or not r["correct"]:
                continue
            answer = r["visible"]
            identity = hashlib.sha256((key + "\0" + answer).encode()).hexdigest()
            record = {"request": key, "question": q[key]["prompt"], "answer": answer}
            if items.setdefault(identity, record) != record:
                raise ValueError("Response identity collision")
            mapping[arm].append(identity)
    return dict(sorted(items.items())), mapping


def report():
    rows, mapping = enroll()
    labels = read(LABELS)
    if labels.keys() != rows.keys():
        raise ValueError(
            "Each unique completed strict pass requires an individual judgment"
        )
    counts = {}
    for arm, keys in mapping.items():
        c = Counter(labels[k]["judgment"] for k in keys)
        if c.keys() - {"clear_fault", "no_clear_fault"}:
            raise ValueError("Unrecognized review judgment")
        s = read(OUT / "scores/development/thinking/batch-8" / (arm + ".json"))
        if len(s["rows"]) != 224:
            raise ValueError("Incomplete development scores")
        original = sum(r["primary"] for r in s["rows"])
        counts[arm] = {
            "strict_passes": len(keys),
            **c,
            "original_224": original,
            "after_clear_fault_exclusion_224": original - c["clear_fault"],
        }
    result = {
        "label_sha256": digest(LABELS),
        "counts": counts,
        "assignments": mapping,
        "rows": {k: {**r, **labels[k]} for k, r in rows.items()},
        "scope": "Post hoc assessment of every completed strict instruction pass for three fixed 512-update fits. One automated reviewer saw the complete prompts and visible answers with model labels withheld. Previously inspected examples could be recognizable. A clear fault requires a specific missing deliverable, explicit contradiction or demonstrable error. Remaining responses are not certified factual or stylistic successes. Preserve original strict scores.",
    }
    save(OUT / "grounded-work/instruction-review.json", result)
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("items", "report"))
    a = p.parse_args()
    if a.action == "items":
        print(json.dumps(enroll()[0], ensure_ascii=False, indent=2))
    else:
        report()
