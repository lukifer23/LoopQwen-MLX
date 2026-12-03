"""Isolate retrieval, calculation and answer delivery on known development reports."""

import argparse
import re
from collections import Counter
from decimal import Decimal
from fractions import Fraction

import numpy as np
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


def returned_literal_in_work(text, literal):
    # Use exactly the renderer's numeric spelling and search only generated
    # work before the first closing thought. Never search the prompt or answer.
    pattern = rf"(?<![\w.,+−-]){re.escape(literal)}(?![\w]|[.,]\d)"
    return bool(re.search(pattern, text.partition("</think>")[0]))


def paired_changes(rows):
    by_condition = {}
    for row in rows:
        group = row["group"]
        cell = by_condition.setdefault(row["condition"], {})
        if group in cell:
            raise ValueError("Expected one source per independent report and condition")
        cell[group] = row
    pairs = {}
    for old, new in (
        ("whole-report", "passage"),
        ("passage", "program"),
        ("program", "correct-return"),
        ("program", "wrong-return"),
        ("correct-return", "wrong-return"),
    ):
        a, b = by_condition[old], by_condition[new]
        if a.keys() != b.keys() or not a:
            raise ValueError("Unpaired intervention sources")
        change = {"rescued": [], "spoiled": [], "both_correct": [], "both_wrong": []}
        adopted = []
        diffs = []
        for group in sorted(a):
            left, right = a[group], b[group]
            if left["source"] != right["source"]:
                raise ValueError("Mismatched report question")
            start = left["correct"] and left["completed"]
            end = right["correct"] and right["completed"]
            name = (
                ("both_correct" if start else "rescued")
                if end
                else ("spoiled" if start else "both_wrong")
            )
            change[name].append(right["source"])
            diffs.append(int(end) - int(start))
            if (
                new == "wrong-return"
                and right["completed"]
                and right["matches_inflated"]
                and not (left["completed"] and left["matches_inflated"])
            ):
                adopted.append(right["source"])
        rng = np.random.default_rng(12031)
        draws = rng.choice(diffs, size=(10000, len(diffs))).mean(axis=1)
        pairs[f"{old}-to-{new}"] = {
            "n": len(diffs),
            "mean_gain": float(np.mean(diffs)),
            "paired_95_interval": np.quantile(draws, [0.025, 0.975]).tolist(),
            **change,
            "newly_delivered_inflated_value": adopted,
        }
    return pairs


def summarize(arm, protocol="thinking"):
    pin = read(ROOT / "finance-interventions.json")
    if (
        digest(DATA / "finance-interventions.json") != pin["sha256"]
        or digest(DATA / "development.json") != pin["dev_sha256"]
    ):
        raise ValueError("Financial intervention panel identity differs")
    sources = pin["sources"]
    verified = {r["id"]: r for r in sources if "calculated" in r}
    cohort = read(DATA / "finance-interventions.json")
    preds = {}
    batch_hashes = {}
    model_identity = None
    seconds = {}
    for split in ("development", "finance-interventions"):
        path = OUT / "generation" / split / protocol / "batch-8" / arm
        expected_cohort = pin["dev_sha256"] if split == "development" else pin["sha256"]
        observed = []
        seconds[split] = 0.0
        for p in sorted(path.glob("*.json")):
            batch = read(p)
            ident = batch["identity"]
            if (
                ident["cohort"] != expected_cohort
                or ident["protocol"] != protocol
                or ident["width"] != 8
            ):
                raise ValueError(f"Different cohort or serving policy in {p}")
            serving = (ident["model"], ident["quantization"], tuple(ident["stops"]))
            if model_identity is not None and serving != model_identity:
                raise ValueError(
                    "Evidence interventions changed the model or stopping policy"
                )
            model_identity = serving
            batch_hashes[str(p)] = digest(p)
            seconds[split] += batch["batch_seconds"]
            for r in batch["rows"]:
                if r["id"] in preds:
                    raise ValueError(f"Duplicate prediction {r['id']}")
                observed.append((r["id"], r["group"]))
                preds[r["id"]] = r
        expected = [(r["id"], r["group"]) for r in read(DATA / (split + ".json"))]
        if observed != expected:
            raise ValueError(
                f"Incomplete or misordered financial panel for {arm}/{split}"
            )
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
        inflated = src["wrong_value"]
        false_tolerance = max(float(tol), 1e-5)
        if (
            min(abs(inflated - float(gold)), abs(inflated - float(exact)))
            <= float(tol) + false_tolerance
        ):
            raise ValueError("Inflated and supported value grading regions overlap")
        matches_inflated = v is not None and abs(v - inflated) <= false_tolerance
        result.append(
            {
                "id": row["id"],
                "group": p["group"],
                "matches_inflated": matches_inflated,
                "supported_literal_in_work": returned_literal_in_work(
                    p["text"], f"{float(value):.9g}"
                ),
                "inflated_literal_in_work": returned_literal_in_work(
                    p["text"], f"{inflated:.9g}"
                ),
                "source": row["source"],
                "condition": row["family"],
                "correct": correct,
                "completed": not p["capped"],
                "visible_number": v,
                "follows_wrong": row["family"] == "wrong-return" and matches_inflated,
            }
        )
    stats = {}
    for stage in sorted({r["condition"] for r in result}):
        rs = [r for r in result if r["condition"] == stage]
        stats[stage] = {
            "n": len(rs),
            "correct": sum(r["correct"] for r in rs),
            "completed": sum(r["completed"] for r in rs),
            "supported_literal_in_work": sum(
                r["supported_literal_in_work"] for r in rs
            ),
            "inflated_literal_in_work": sum(r["inflated_literal_in_work"] for r in rs),
            "supported_literal_without_completed_correct": sum(
                r["supported_literal_in_work"] and not (r["completed"] and r["correct"])
                for r in rs
            ),
            "visible_number": sum(r["visible_number"] is not None for r in rs),
            "completed_correct": sum(r["correct"] and r["completed"] for r in rs),
            "wrong_value": sum(r["follows_wrong"] for r in rs),
        }
    folder = OUT / "finance-interventions"
    if protocol != "thinking":
        folder = folder / protocol
    save(
        folder / (arm + ".json"),
        {
            "summary": stats,
            "rows": result,
            "paired": paired_changes(result),
            "service_seconds": seconds,
            "cohort": pin["sha256"],
            "batches": batch_hashes,
            "metric": "Last visible numeric extraction within the publisher rounding tolerance. The paired endpoint additionally requires an uncapped delivery. Percentile bootstrap resamples independent reports. Development service time is for the entire original 224 requests.",
        },
    )
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "arm", help="Use build to enroll, or give the name of a decoded release"
    )
    p.add_argument(
        "--protocol", choices=("thinking", "thinking-reserve"), default="thinking"
    )
    arg = p.parse_args()
    build() if arg.arm == "build" else summarize(arg.arm, arg.protocol)
