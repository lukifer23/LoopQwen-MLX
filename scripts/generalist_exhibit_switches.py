"""Compare operand-grounding switches with equally frequent switches on difficult requests."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_data import REQUESTS
from scripts.generalist_calculator_results import ACTORS, FOLDER, correct, paired
from scripts.generalist_calculator_transfer import PUBLIC, SPLIT


def compare(arm, transfer=False):
    split = SPLIT if transfer else "exhibits"
    public = PUBLIC if transfer else REQUESTS
    path = FOLDER / "agreement" / split / (arm + ".json")
    result = read(path)
    rows = result["rows"]
    original = read(FOLDER / split / (arm + ".json"))
    native = {}
    for fn, sha in original["raw"].items():
        p = Path(fn)
        if digest(p) != sha:
            raise ValueError("Different native generation")
        for r in read(p)["rows"]:
            native[r["id"]] = r
    q = read(public)
    if [r["id"] for r in rows] != [r["id"] for r in q] or set(native) != {
        r["id"] for r in q
    }:
        raise ValueError("Different requests")
    eligible = [
        i
        for i, r in enumerate(rows)
        if r["native_plan"] and r["retrieval"]["method"] != "named-cell"
    ]
    policies = {}
    for rule in ("grounded", "agreement"):
        chosen = {i for i in eligible if rows[i][rule]}
        count = len(chosen)
        alternatives = {
            rule: chosen,
            "longest_prompt": set(
                sorted(eligible, key=lambda i: (-len(q[i]["prompt_ids"]), q[i]["id"]))[
                    :count
                ]
            ),
            "longest_generation": set(
                sorted(
                    eligible,
                    key=lambda i: (-len(native[q[i]["id"]]["ids"]), q[i]["id"]),
                )[:count]
            ),
            "lowest_retrieval_score": set(
                sorted(
                    eligible,
                    key=lambda i: (
                        rows[i]["retrieval"].get("score", float("-inf")),
                        q[i]["id"],
                    ),
                )[:count]
            ),
        }
        records = {}
        for name, selected in alternatives.items():
            counts = Counter()
            groups = defaultdict(list)
            for i, row in enumerate(rows):
                old = row["flags"]["retrieved"]
                yes = i in selected
                hit = (
                    correct(row["native_plan"]["value"], row["gold"], True)
                    if yes
                    else old
                )
                if yes:
                    status = (
                        ("rescues" if hit else "unchanged_errors")
                        if not old
                        else ("unnecessary_correct_switches" if hit else "spoils")
                    )
                    counts[status] += 1
                groups[row["unit"]].append(hit)
            if sum(counts.values()) != count or any(
                len(v) != 4 for v in groups.values()
            ):
                raise ValueError("Unequal switch count or incomplete groups")
            records[name] = {
                "changed_to_native": count,
                "switches": counts,
                "complete": {u: all(v) for u, v in groups.items()},
            }
        main = records[rule]["complete"]
        if sum(main.values()) != result["complete"][rule]:
            raise ValueError("Different gate or label")
        for comp in records.values():
            comp["paired_gate_vs_this_rule"] = paired(main, comp["complete"])
            comp["complete_count"] = sum(comp["complete"].values())
        policies[rule] = records
    save(
        FOLDER / "agreement/switches" / split / (arm + ".json"),
        {
            "source": digest(path),
            "requests": digest(public),
            "eligible": len(eligible),
            "policies": policies,
            "scope": "Open descriptive comparison. Each alternative accepts the same number of executable proposals among the same requests. Length and retrieval-score rankings assume batched arrival and require no correctness labels. All native decodes already incurred for every rule.",
        },
    )
    print(
        arm,
        {
            r: {n: c["complete_count"] for n, c in methods.items()}
            for r, methods in policies.items()
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ACTORS)
    p.add_argument("--transfer", action="store_true")
    compare(**vars(p.parse_args()))
