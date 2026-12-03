"""Pair the same-size instruction release with the other three reviewed direct readers."""

from collections import Counter

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import paired
from scripts.generalist_direct_instruction_review import ARMS, LABELS, collect
from scripts.generalist_material import OUT, ROOT


def report():
    arm = "instruct-q4"
    items, assign, inputs = collect((arm,))
    extension = ROOT / "sibling-instruction.json"
    prior = read(LABELS)
    extra = read(extension)
    keys = {k for r in items for k in r["replies"]}
    if keys - prior.keys() != extra.keys():
        raise ValueError("Missing or redundant review")
    reviewed = prior | extra
    rows = assign[arm]
    counts = Counter()
    for r in rows.values():
        grade = (
            reviewed[r["key"]]["grade"]
            if r["key"]
            else "unfinished"
            if r["capped"]
            else "empty"
        )
        r["grade"] = grade
        counts[grade] += 1
        counts["strict"] += r["strict"]
        counts["strict_and_complete"] += r["strict"] and grade == "complete"
    previous = OUT / "practical-direct/instruction-delivery.json"
    old = read(previous)
    effects = {}
    for name in ARMS:
        actual = {k: v["grade"] == "complete" for k, v in rows.items()}
        control = {
            k: v["grade"] == "complete" for k, v in old["assignments"][name].items()
        }
        effects[name] = paired(actual, control)
    save(
        OUT / "practical-direct/sibling-instruction.json",
        {
            "arm": arm,
            "counts": counts,
            "effects": effects,
            "assignments": rows,
            "design": digest(ROOT / "sibling-instruction.md"),
            "review": digest(extension),
            "prior_grades": digest(LABELS),
            "prior_result": digest(previous),
            "inputs": inputs,
            "identical_replies_reused": len(keys & prior.keys()),
        },
    )
    print(counts, effects)


if __name__ == "__main__":
    report()
