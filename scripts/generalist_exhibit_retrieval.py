"""Compile verified training demonstrations; evaluate retrieved programs on disjoint companies."""

import argparse
import json
import re
import sqlite3
import tempfile
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from loopqwen.exhibit_retrieval import (
    align,
    ask,
    literal,
    open_index,
    table_query,
    terms,
)
from loopqwen.io import digest, read, save
from scripts.generalist_calculator_data import PANEL, PIN, REQUESTS
from scripts.generalist_calculator_results import FOLDER, correct, program_shape
from scripts.generalist_material import DATA, ROOT

DESIGN = ROOT / "exhibit-retrieval.md"
INDEX = DATA / "exhibit-examples.sqlite"
TRAINING = FOLDER / "training-exhibits.json"


def compile_example(world):
    original = world["forks"][0]
    table, question = table_query(original["prompt"])
    cells = defaultdict(list)
    for i, row in enumerate(table[1:], 1):
        for j, value in enumerate(row[1:], 1):
            if not row[0].strip() or not table[0][j].strip():
                continue
            try:
                n = Fraction(literal(value))
            except ValueError:
                continue
            cells[n].append((i, j))
    axes = [[], []]
    operations = []
    for name, left, right in re.findall(
        r"(\w+)\(([^(),]+), ([^(),]+)\)", world["expert_program"]
    ):
        args = []
        for raw in (left, right):
            if raw.startswith("#"):
                args.append(f"r{int(raw[1:]) + 1}")
            elif raw.startswith("const_"):
                args.append(raw[6:].replace("m", "-"))
            else:
                [pair] = cells[Fraction(raw.replace(",", ""))]
                location = []
                for axis, j in zip(axes, pair, strict=True):
                    if j not in axis:
                        axis.append(j)
                    location.append(axis.index(j))
                args.append(location)
        operations.append((name, args))
    if len(original["steps"]) == len(operations) + 1:
        operations.append(("multiply", [f"r{len(operations)}", "100"]))
    plan = {"question": question, "program": operations}
    for inds, labels, key in zip(
        axes, ([r[0] for r in table[1:]], table[0][1:]), ("rows", "cols"), strict=True
    ):
        roles = [
            {"label": labels[j - 1], "position": (j - 1) / max(1, len(labels) - 1)}
            for j in inds
        ]
        if tuple(inds) != align(roles, labels, question, question):
            raise ValueError("Compilation lost a source coordinate")
        plan[key] = roles
    return (
        " ".join(sorted(terms(question, question))),
        world["id"],
        json.dumps(plan, separators=(",", ":")),
    )


def build():
    pin = read(PIN)
    if digest(TRAINING) != pin["training_worlds"]:
        raise ValueError("Changed training demonstrations")
    start = time.perf_counter()
    worlds = read(TRAINING)["worlds"]
    if len(worlds) != 128 or {w["company"] for w in worlds} & set(
        pin["evaluation_companies"]
    ):
        raise ValueError("Overlapping demonstration source")
    INDEX.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=INDEX.parent) as folder:
        tmp = Path(folder) / "index.sqlite"
        db = sqlite3.connect(tmp)
        with db:
            db.execute(
                "CREATE VIRTUAL TABLE examples USING fts5(terms,source UNINDEXED,plan UNINDEXED)"
            )
            db.executemany(
                "INSERT INTO examples VALUES (?,?,?)",
                (compile_example(w) for w in worlds),
            )
            db.execute("CREATE TABLE registration (sources, design)")
            db.execute(
                "INSERT INTO registration VALUES (?,?)",
                (digest(TRAINING), digest(DESIGN)),
            )
        db.close()
        tmp.replace(INDEX)
    return time.perf_counter() - start


def evaluate(seconds):
    pin = read(PIN)
    if digest(REQUESTS) != pin["requests"] or digest(PANEL) != pin["evaluation"]:
        raise ValueError("Public panel differs")
    public = read(REQUESTS)
    worlds = read(PANEL)["worlds"]
    start = time.perf_counter()
    db = open_index(INDEX)
    if db.execute("SELECT * FROM registration").fetchone() != (
        digest(TRAINING),
        digest(DESIGN),
    ):
        raise ValueError("Foreign exemplar index")
    restore = time.perf_counter() - start
    # Seal answers before looking at a single target or gold program.
    predictions = []
    for q in public:
        start = time.perf_counter()
        result = ask(db, q["prompt"])
        predictions.append(
            {"id": q["id"], "delivery": result, "seconds": time.perf_counter() - start}
        )
    db.close()
    summary = Counter()
    complete = {}
    strata = defaultdict(Counter)
    for i, world in enumerate(worlds):
        hits = []
        for f, r in zip(world["forks"], predictions[i * 4 : i * 4 + 4], strict=True):
            if r["id"] != f"{world['id']}/{f['edition']}/{f['query']}":
                raise ValueError("ID mismatch")
            answer = r["delivery"]
            hit = correct(answer["answer"], f["gold"], not f["query"])
            r["correct"] = hit
            hits.append(hit)
            summary[answer["method"]] += 1
            if answer["method"] == "executed" and f["steps"]:
                a, b = program_shape(answer["steps"]), program_shape(f["steps"])
                r["same_literal_multiset"], r["same_binary_operator_multiset"] = (
                    a[0] == b[0],
                    a[1] == b[1],
                )
                summary["executed_matching_literal_multiset"] += r[
                    "same_literal_multiset"
                ]
                summary["executed_matching_binary_operator_multiset"] += r[
                    "same_binary_operator_multiset"
                ]
        complete[world["company"]] = all(hits)
        summary["complete"] += all(hits)
        summary["affected_correct"] += sum(hits[::2])
        summary["stable_correct"] += sum(hits[1::2])
        strata[world.get("question_origin", "publisher wording")].update(
            worlds=1,
            complete=int(all(hits)),
            affected_correct=sum(hits[::2]),
            stable_correct=sum(hits[1::2]),
        )
    latencies = [r["seconds"] for r in predictions]
    result = {
        "design": digest(DESIGN),
        "public_queries": pin["requests"],
        "source_cohort": pin["training_worlds"],
        "index_sha256": digest(INDEX),
        "sqlite_version": sqlite3.sqlite_version,
        "index_bytes": INDEX.stat().st_size,
        "build_seconds": seconds,
        "restore_seconds": restore,
        "query_seconds": sum(latencies),
        "median_query_seconds": float(np.median(latencies)),
        "p95_query_seconds": float(np.quantile(latencies, 0.95)),
        "worlds": len(worlds),
        "requests": len(public),
        "counts": summary,
        "wording": strata,
        "complete": complete,
        "predictions": predictions,
    }
    save(FOLDER / "retrieved-programs.json", result)
    print(
        dict(summary),
        "service",
        result["query_seconds"],
        "index bytes",
        result["index_bytes"],
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    evaluate(build())
