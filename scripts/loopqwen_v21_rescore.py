"""Rescore the archived v2.1 natural answers with the corrected grader.

This script is read-only with respect to the archived evidence. It reads
``mechanism/grades.json.gz`` and the frozen cohorts, writes a separate
``rescore.json`` (and a per-case audit beside it), and never rewrites
``grade.json`` or ``grades.json.gz``, so the original gate receipt stays exactly as
it was published.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path

from loopqwen.io import digest, save
from loopqwen.v21_eval import paired_bootstrap
from loopqwen.v21_grading import check_pairs, grade, strict_verdict
from loopqwen.worlds import reference

DATA = Path("research/sources/loopqwen-v21/worlds")
OUT = Path("docs/measurements/loopqwen-v21/mechanism")
FAMILIES = ("routing", "ledger", "power")


def load_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def cohort_index():
    index = {}
    for name in ("holdout", "natural"):
        for row in load_gz(DATA / (name + ".json.gz")):
            index[row["case_id"]] = row
    return index


def rescore_block(rows, index):
    graded = []
    for row in rows:
        source = index[row["case_id"]]
        result = grade(
            row["family"],
            row["expected"],
            row["text"],
            source["instance"],
            row.get("missing", False),
        )
        endpoint = None
        if row["family"] == "ledger":
            try:
                executed = reference.execute(source["instance"])
                endpoint = executed["endpoint"] if executed["ok"] else None
            except Exception:  # noqa: BLE001 - a malformed instance must not stop the audit
                endpoint = None
        graded.append(
            {
                "case_id": row["case_id"],
                "lineage": source["lineage"],
                "family": row["family"],
                "transitions": row["transitions"],
                "missing": row.get("missing", False),
                "expected": row["expected"],
                "text": row["text"],
                "original_correct": row["correct"],
                "endpoint": endpoint,
                "query": source["instance"].get("query"),
                **result,
            }
        )
    return graded


def summarise(graded):
    overall = {
        "correct": sum(row["correct"] for row in graded),
        "complete": sum(row["complete"] for row in graded),
        "total": len(graded),
    }
    overall["correct_rate"] = overall["correct"] / overall["total"]
    overall["complete_rate"] = overall["complete"] / overall["total"]
    families = {}
    for family in FAMILIES:
        subset = [row for row in graded if row["family"] == family]
        families[family] = {
            "correct": sum(row["correct"] for row in subset),
            "complete": sum(row["complete"] for row in subset),
            "total": len(subset),
        }
    classes = Counter(row["class"] for row in graded)
    return {"overall": overall, "families": families, "classes": dict(classes)}


def ledger_breakdown(graded):
    rows = [
        row
        for row in graded
        if row["family"] == "ledger" and not row["missing"] and row["endpoint"]
    ]
    stock = sum(
        1
        for row in rows
        if row["query"] is not None
        and row["fields"].get("stock") == row["endpoint"]["stock"][row["query"]]
    )
    total = sum(1 for row in rows if row["fields"].get("total") == row["endpoint"]["total"])
    complete = sum(1 for row in rows if row["complete"])
    correct = sum(1 for row in rows if row["correct"])
    # Line values are only observable when the answer states per-item values.
    observable = 0
    observable_correct = 0
    for row in rows:
        endpoint = row["endpoint"]
        values = [endpoint["stock"][i] * endpoint["price"][i] for i in range(3)]
        stated = [value for value in values if value > 0]
        numbers = {int(item) for item in re.findall(r"-?\d+", row["text"])}
        if stated and all(value in numbers for value in stated):
            observable += 1
            observable_correct += sum(1 for value in values if value in numbers)
    return {
        "cases": len(rows),
        "stock_correct": stock,
        "total_correct": total,
        "complete": complete,
        "correct": correct,
        "line_value_answers_observable": observable,
        "line_value_correct": observable_correct,
        "line_value_expected": 3 * observable,
    }


def power_strata(graded):
    rows = [row for row in graded if row["family"] == "power" and not row["missing"]]
    strata = {}
    for label, predicate in (
        ("gold_infeasible", lambda row: row["expected"].strip().upper() == "INFEASIBLE"),
        ("gold_feasible", lambda row: row["expected"].strip().upper() != "INFEASIBLE"),
    ):
        subset = [row for row in rows if predicate(row)]
        strata[label] = {
            "correct": sum(row["correct"] for row in subset),
            "complete": sum(row["complete"] for row in subset),
            "total": len(subset),
            "wrong_infeasibility_claims": sum(
                1 for row in subset if row["fields"].get("negative") and not row["correct"]
            ),
        }
    moves = Counter(row["transitions"] for row in rows)
    strata["by_transitions"] = {
        str(key): {
            "correct": sum(row["correct"] for row in rows if row["transitions"] == key),
            "total": sum(1 for row in rows if row["transitions"] == key),
        }
        for key in sorted(moves)
    }
    return strata


def checks(graded):
    return {
        "wrong_infeasibility_claims": sum(
            1
            for row in graded
            if row["family"] == "power"
            and row["fields"].get("negative")
            and row["expected"].strip().upper() != "INFEASIBLE"
        ),
        "contradictory": sum(1 for row in graded if row["class"] == "contradictory"),
        "incomplete": sum(1 for row in graded if row["class"] == "incomplete"),
        "verdict_with_detail": sum(
            1 for row in graded if row["class"] == "verdict_with_detail"
        ),
        "parsed_only_total": sum(
            1
            for row in graded
            if row["family"] == "ledger"
            and row["fields"].get("total") is not None
            and row["fields"].get("stock") is None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grades", type=Path, default=OUT / "grades.json.gz")
    parser.add_argument("--output", type=Path, default=OUT / "rescore.json")
    args = parser.parse_args()

    grades_path = args.grades
    grades = load_gz(grades_path)
    index = cohort_index()
    missing = [
        row["case_id"]
        for block in list(grades["holdout"].values())
        + list(grades["natural_probe"].values())
        + list(grades["natural_free"].values())
        for row in block
        if row["case_id"] not in index
    ]
    if missing:
        raise SystemExit(f"{len(missing)} graded cases are absent from the cohorts")

    report = {
        "source": {
            "grades": str(grades_path),
            "grades_sha256": digest(grades_path),
            "generation": grades.get("generation"),
            "original_gate_preserved": True,
        },
        "natural_free": {},
        "natural_probe": {},
        "holdout": {},
        "audit": {},
        "pairing": {},
    }
    graded_blocks = {}
    for mode in ("natural_free", "natural_probe"):
        for depth, block in grades[mode].items():
            graded = rescore_block(block, index)
            graded_blocks[(mode, str(depth))] = graded
            report[mode][str(depth)] = summarise(graded)
            if mode == "natural_free" and str(depth) == "3":
                report["audit"]["natural_free_3"] = {
                    "checks": checks(graded),
                    "ledger": ledger_breakdown(graded),
                    "power": power_strata(graded),
                }
    for depth, block in grades["holdout"].items():
        graded = rescore_block(block, index)
        report["holdout"][str(depth)] = summarise(graded)
        detail = {}
        for transitions in sorted({row["transitions"] for row in graded}):
            subset = [row for row in graded if row["transitions"] == transitions]
            detail[str(transitions)] = {
                "pooled": {
                    "correct": sum(row["correct"] for row in subset),
                    "total": len(subset),
                },
                "families": {
                    family: {
                        "correct": sum(
                            row["correct"] for row in subset if row["family"] == family
                        ),
                        "total": sum(1 for row in subset if row["family"] == family),
                    }
                    for family in FAMILIES
                },
            }
        report.setdefault("holdout_by_transition", {})[str(depth)] = detail

    for mode in ("natural_free", "natural_probe"):
        left = graded_blocks[(mode, "3")]
        right = graded_blocks[(mode, "1")]
        groups = {}
        for row in left:
            other = next(item for item in right if item["case_id"] == row["case_id"])
            entry = groups.setdefault(row["lineage"], [0, 0, 0])
            entry[0] += int(row["correct"])
            entry[1] += int(other["correct"])
            entry[2] += 1
        report.setdefault("depth_effects", {})[mode] = paired_bootstrap(
            [entry[0] / entry[2] - entry[1] / entry[2] for entry in groups.values()]
        )
        report["pairing"][mode] = check_pairs(
            list(grades[mode]["1"]), list(grades[mode]["3"]), f"{mode} 1-3"
        )
    report["pairing"]["holdout"] = check_pairs(
        list(grades["holdout"]["3"]), list(grades["holdout"]["6"]), "holdout 3-6"
    )

    free = report["natural_free"]
    strict = {}
    delta = {}
    for depth in ("1", "3"):
        rows = graded_blocks[("natural_free", depth)]
        strict[depth] = sum(
            1
            for row in rows
            if row["original_correct"]
            or (
                row["family"] == "power"
                and row["expected"].strip().upper() == "INFEASIBLE"
                and not row.get("missing", False)
                and strict_verdict(row["text"])
            )
        )
        delta[depth] = [
            {
                "case_id": row["case_id"],
                "text": row["text"],
                "class": row["class"],
                "reason": "accepted verdict with surrounding words",
            }
            for row in rows
            if row["correct"] and not row["original_correct"] and not strict_verdict(row["text"])
        ]
    anchors = {
        "exact_sentence": {
            "k3": strict["3"],
            "k1": strict["1"],
            "published_expectation": {"k3": 93, "k1": 80},
        },
        "corrected": {
            "k3": free["3"]["overall"]["correct"],
            "k1": free["1"]["overall"]["correct"],
        },
        "extra_cases": delta,
    }
    anchors["exact_sentence"]["matched_published_expectation"] = (
        strict["3"] == 93 and strict["1"] == 80
    )
    report["anchors"] = anchors

    save(args.output, report)
    audit_path = OUT / "rescore-cases.json.gz"
    audit = {
        "natural_free": {
            str(depth): rescore_block(block, index)
            for depth, block in grades["natural_free"].items()
        },
        "natural_probe": {
            str(depth): rescore_block(block, index)
            for depth, block in grades["natural_probe"].items()
        },
        "holdout": {
            str(depth): rescore_block(block, index)
            for depth, block in grades["holdout"].items()
        },
    }
    with gzip.open(audit_path, "wt", encoding="utf-8") as stream:
        json.dump(audit, stream, sort_keys=True)
    report["source"]["cases"] = str(audit_path)
    report["source"]["cases_sha256"] = digest(audit_path)
    save(args.output, report)
    print(
        json.dumps(
            {
                "anchors": anchors,
                "free_k3": free["3"],
                "free_k1": free["1"],
                "probe_k3": report["natural_probe"]["3"]["overall"],
                "holdout_k3": report["holdout"]["3"]["overall"],
                "holdout_k6": report["holdout"]["6"]["overall"],
                "checks": report["audit"]["natural_free_3"]["checks"],
                "ledger": report["audit"]["natural_free_3"]["ledger"],
                "power": report["audit"]["natural_free_3"]["power"],
                "pairing": report["pairing"],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
