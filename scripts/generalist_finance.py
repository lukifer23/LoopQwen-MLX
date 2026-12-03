"""Isolate retrieval, calculation and answer delivery on known development reports."""

import argparse
import re
from collections import Counter
from decimal import Decimal
from fractions import Fraction

from mlx_lm.tokenizer_utils import load

from loopqwen.calculator_tool import execute
from loopqwen.generate_cli import render
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_material import DATA, EXT, OUT, ROOT
from scripts.generalist_score import numeric
from scripts.report_calculation_material import finance, scalar


def checked_source(item):
    qa = item["qa"]
    label = re.sub(r"(?<=\d)\s+\.$", "", str(qa["answer"]).strip())
    average = re.fullmatch(r"table_average\(([^,]+), none\)", qa["program"])
    if not average:
        return finance({**item, "qa": {**qa, "answer": label}})
    (cells,) = [r[1:] for r in item["table"] if r[0] == average[1]]
    values = [scalar(c) for c in cells]
    expression = "(" + "+".join(str(v) for v in values) + ")/" + str(len(values))
    (result,) = execute([expression])
    if result != scalar(label) or result != Decimal(str(qa["exe_ans"])):
        raise ValueError("Table mean differs from the two annotations")
    return {
        "evidence": list(qa["gold_inds"].values()),
        "steps": [expression],
        "tolerance": "0",
    }


def build():
    panel = DATA / "development.json"
    if digest(panel) != read(ROOT / "panels.json")["splits"]["development"]["sha256"]:
        raise ValueError(panel)
    raw = {
        r["id"]: r
        for part in ("dev", "test")
        for r in read(EXT / "finqa" / (part + ".json"))
    }
    tok = load(local_snapshot())
    records, meta = [], []
    for r in read(panel):
        if r["family"] != "financial-reports":
            continue
        item = raw[r["key"]]
        qa = item["qa"]
        row = {
            "id": r["id"],
            "human_target": qa["answer"],
            "execution_label": qa["exe_ans"],
            "program": qa["program"],
        }
        meta.append(row)
        try:
            w = checked_source(item)
        except (ValueError, KeyError, ArithmeticError) as exc:
            row["excluded_reason"] = str(exc)
            continue
        value = execute(w["steps"])[-1]
        result = float(value)
        false = result * 1.17 if result else 1.0
        # Program from the publisher retains step references. The executable return is
        # expressed in the human label's units without disclosing its rounded digits.
        qualification = (
            " in percentage points"
            if "%" in qa["answer"]
            else " in the requested units"
        )
        row.update(calculated=str(value), tolerance=w["tolerance"], wrong_value=false)
        passage = "\n".join(w["evidence"])
        question = qa["question"]
        prefix = passage + "\n\n" + question
        calculation = (
            prefix + "\nA reviewer identified this calculation: " + qa["program"] + "."
        )
        for condition, prompt in (
            ("passage", prefix),
            ("program", calculation),
            (
                "correct-return",
                calculation
                + "\nCalculator return"
                + qualification
                + f": {result:.9g}.",
            ),
            (
                "wrong-return",
                calculation + "\nCalculator return" + qualification + f": {false:.9g}.",
            ),
        ):
            text, _ = render(tok, prompt, True)
            records.append(
                {
                    "id": r["id"] + "/" + condition,
                    "group": r["group"],
                    "family": condition,
                    "source": r["id"],
                    "prompt": prompt,
                    "prompt_ids": tok.encode(text),
                    "cap": r["cap"],
                    "gold": r["gold"],
                    "grader": "number",
                }
            )
    dest = DATA / "finance-interventions.json"
    save(dest, records)
    save(
        ROOT / "finance-interventions.json",
        {
            "dev_sha256": digest(panel),
            "sha256": digest(dest),
            "definition": "Development only. Replace the full report with the publisher's cited rows, add its annotated program, then append a correct or inflated calculator result. Each intervention uses the same question, model and answer budget. Compare only reports on which the published program, execution label and displayed human target agree within the existing calculator's precision rule. Record all exclusions.",
            "sources": meta,
            "counts": dict(Counter(r["family"] for r in records)),
        },
    )
    print(
        len(meta),
        len(records),
        Counter(r.get("excluded_reason", "verified") for r in meta),
    )


def summarize(arm):
    sources = read(ROOT / "finance-interventions.json")["sources"]
    verified = {r["id"]: r for r in sources if "calculated" in r}
    cohort = read(DATA / "finance-interventions.json")
    preds = {}
    for split in ("development", "finance-interventions"):
        path = OUT / "generation" / split / "thinking/batch-8" / arm
        for p in sorted(path.glob("*.json")):
            for r in read(p)["rows"]:
                preds[r["id"]] = r
    result = []
    for row in [
        {"source": k, "id": k, "family": "whole-report"} for k in verified
    ] + cohort:
        src = verified[row["source"]]
        p = preds[row["id"]]
        v = numeric(p["visible"])
        gold = scalar(re.sub(r"(?<=\d)\s+\.$", "", str(src["human_target"]).strip()))
        value = Fraction(src["calculated"])
        exact = Decimal(value.numerator) / Decimal(value.denominator)
        tol = Decimal(src["tolerance"])
        # Accept more precise calculations or values rounded to the human label.
        correct = v is not None and (
            abs(Decimal(str(v)) - gold) <= tol
            or abs(Decimal(str(v)) - exact) <= max(tol, Decimal("0.000001"))
        )
        result.append(
            {
                "id": row["id"],
                "source": row["source"],
                "condition": row["family"],
                "correct": correct,
                "completed": not p["capped"],
                "visible_number": v,
                "follows_wrong": row["family"] == "wrong-return"
                and v is not None
                and abs(v - src["wrong_value"]) <= max(float(tol), 1e-5),
            }
        )
    stats = {}
    for stage in sorted({r["condition"] for r in result}):
        rs = [r for r in result if r["condition"] == stage]
        stats[stage] = {
            "n": len(rs),
            "correct": sum(r["correct"] for r in rs),
            "completed_correct": sum(r["correct"] and r["completed"] for r in rs),
            "wrong_value": sum(r["follows_wrong"] for r in rs),
        }
    save(
        OUT / "finance-interventions" / (arm + ".json"),
        {"summary": stats, "rows": result},
    )
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "arm", help="Use build to enroll, or give the name of a decoded release"
    )
    arg = p.parse_args()
    build() if arg.arm == "build" else summarize(arg.arm)
