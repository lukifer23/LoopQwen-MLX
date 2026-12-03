"""Test a label-blind executable fallback against all genuine ordinary model answers."""

import argparse
import math
import sqlite3
import time
from collections import Counter
from contextlib import closing

from loopqwen.exhibit_alignment import ask as aligned
from loopqwen.exhibit_retrieval import ask, open_index, route_report
from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import FOLDER, PARENT, correct
from scripts.generalist_content import content
from scripts.generalist_exhibit_retrieval import INDEX, TRAINING
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_score import grade, numeric


def agrees(text, target, tolerance):
    value = numeric(text)
    return value is not None and abs(value - target) <= tolerance + 1e-9


def calibrate(reader=ask):
    with closing(open_index(INDEX)) as db:
        examples = db.execute(
            "SELECT terms,source,plan FROM examples ORDER BY rowid"
        ).fetchall()
    worlds = read(TRAINING)["worlds"]
    companies = {w["id"]: w["company"] for w in worlds}
    if set(companies) != {r[1] for r in examples}:
        raise ValueError("Different training reports and index")
    seen = set()
    predictions = []
    for w in worlds:
        company = w["company"]
        if company in seen:
            continue
        seen.add(company)
        with closing(sqlite3.connect(":memory:")) as temp:
            temp.execute(
                "CREATE VIRTUAL TABLE examples USING fts5(terms,source UNINDEXED,plan UNINDEXED)"
            )
            temp.executemany(
                "INSERT INTO examples VALUES (?,?,?)",
                (r for r in examples if companies[r[1]] != company),
            )
            outputs = [
                route_report(temp, f["prompt"], reader=reader) for f in w["forks"][::2]
            ]
        valid = all(r is not None for r in outputs)
        predictions.append(
            {
                "company": company,
                "world": w["id"],
                "attempted_both": valid,
                "overlap": min(r["question_overlap"] for r in outputs)
                if valid
                else None,
                "correct": valid
                and all(
                    correct(r["answer"], f["gold"], True)
                    for r, f in zip(outputs, w["forks"][::2], strict=True)
                ),
            }
        )
    cutoffs = []
    for cut in (0.15, 0.30, 0.45, 0.60, 0.75, 0.90):
        rows = [r for r in predictions if r["attempted_both"] and r["overlap"] >= cut]
        n = len(rows)
        k = sum(r["correct"] for r in rows)
        z = 1.959963984540054
        lo = (
            (k + 0.5 * z * z - z * math.sqrt(k * (1 - k / n) + 0.25 * z * z))
            / (n + z * z)
            if n
            else 0.0
        )
        cutoffs.append({"cut": cut, "companies": n, "correct": k, "wilson_lower": lo})
    eligible = [r for r in cutoffs if r["companies"] >= 8 and r["wilson_lower"] > 0.5]
    cut = max(eligible, key=lambda r: r["companies"])["cut"] if eligible else None
    return {"cutoffs": cutoffs, "selected": cut, "rows": predictions}


def main(use_alignment=False):
    reader = aligned if use_alignment else ask
    calib = calibrate(reader)
    pin = read(ROOT / "panels.json")["splits"]["development"]["sha256"]
    panel = DATA / "development.json"
    if digest(panel) != pin:
        raise ValueError("Mismatched common evaluation")
    questions = read(panel)
    tick = time.perf_counter()
    with closing(open_index(INDEX)) as db:
        routed = {
            r["id"]: route_report(db, r["prompt"], reader=reader) for r in questions
        }
    sec = time.perf_counter() - tick
    verified = {
        r["id"]: r
        for r in read(ROOT / "finance-interventions.json")["sources"]
        if "calculated" in r
    }
    results = []
    for protocol in ("thinking", "thinking-long", "native-direct"):
        for arm in ("base", PARENT):
            score_path = (
                OUT / "scores/development" / protocol / "batch-8" / (arm + ".json")
            )
            content_path = OUT / "content/development" / protocol / (arm + ".json")
            screen = {r["id"]: r["screen"] for r in read(content_path)["rows"]}
            strict = {r["id"]: r for r in read(score_path)["rows"]}
            paths = sorted(
                (OUT / "generation/development" / protocol / "batch-8" / arm).glob(
                    "*.json"
                )
            )
            native = {r["id"]: r["visible"] for p in paths for r in read(p)["rows"]}
            if {r["id"] for r in questions} != set(
                native
            ) or strict.keys() != native.keys():
                raise ValueError("Incomplete native delivery")
            for policy in ("all", "calibrated"):
                totals = Counter()
                detail = []
                for q in questions:
                    key = q["id"]
                    raw = native[key]
                    row = strict[key]
                    answer = routed[key]
                    use = answer is not None and (
                        policy == "all"
                        or (
                            calib["selected"] is not None
                            and answer["question_overlap"] >= calib["selected"]
                        )
                    )
                    val = answer["answer"] if use else raw
                    pre = bool(row["primary"])
                    before = bool(screen.get(key, row.get("strict_checker", False)))
                    if use:
                        if q["grader"] == "ifeval":
                            raise ValueError(
                                "Run the official instruction checker on a routed instruction."
                            )
                        hit, after = grade(q, val), content(q, val)
                    else:
                        hit, after = pre, before
                    totals.update(
                        n=1,
                        routed=int(use),
                        primary_before=pre,
                        primary_after=hit,
                        content_before=before,
                        content_after=after,
                        rescues=hit and not pre,
                        spoils=pre and not hit,
                        content_rescues=after and not before,
                        content_spoils=before and not after,
                    )
                    if key in verified:
                        spec = verified[key]
                        target = numeric(str(spec["human_target"]))
                        tol = float(spec["tolerance"])

                        totals.update(
                            qualified_finance=1,
                            within_published_precision_before=agrees(raw, target, tol),
                            within_published_precision_after=agrees(val, target, tol),
                        )
                    if use:
                        detail.append(
                            {
                                "id": key,
                                "reader_answer": raw,
                                "route_answer": val,
                                "primary_before": pre,
                                "primary_after": hit,
                            }
                        )
                results.append(
                    {
                        "arm": arm,
                        "protocol": protocol,
                        "policy": policy,
                        "raw_native_scores": digest(score_path),
                        "raw_native_outputs": {str(p): digest(p) for p in paths},
                        "counts": totals,
                        "substitutions": detail,
                    }
                )
    save(
        FOLDER
        / (
            "ordinary-fallback-aligned.json"
            if use_alignment
            else "ordinary-fallback.json"
        ),
        {
            "design": digest(ROOT / "report-fallback.md"),
            "panel": pin,
            "index": digest(INDEX),
            "calibration": calib,
            **(
                {"alignment_design": digest(ROOT / "exhibit-alignment.md")}
                if use_alignment
                else {}
            ),
            "route_cpu_seconds": sec,
            "routed_outputs": {k: v for k, v in routed.items() if v is not None},
            "results": results,
        },
    )
    print(
        "calibrated cutoff",
        calib["selected"],
        "scanned",
        len(questions),
        "seconds",
        sec,
    )
    for r in results:
        if r["policy"] == "all":
            c = r["counts"]
            print(
                r["arm"],
                r["protocol"],
                c["routed"],
                c["primary_before"],
                c["primary_after"],
                c["within_published_precision_before"],
                c["within_published_precision_after"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned", action="store_true")
    main(parser.parse_args().aligned)
