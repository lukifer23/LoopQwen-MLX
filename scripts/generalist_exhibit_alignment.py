"""Compare lexical neighbors and joint heading alignment on complete exhibit revisions."""

import argparse
import sqlite3
import time
from collections import Counter, defaultdict
from decimal import Decimal
from functools import partial
from pathlib import Path

import numpy as np

from loopqwen.exhibit_alignment import ask as joint
from loopqwen.exhibit_retrieval import ask, open_index
from loopqwen.io import digest, read, save
from scripts.generalist_calculator_data import PANEL, PIN, REQUESTS
from scripts.generalist_calculator_results import FOLDER, correct
from scripts.generalist_exhibit_retrieval import TRAINING
from scripts.generalist_material import ROOT
from scripts.report_calculation_material import scalar

DESIGN = ROOT / "exhibit-alignment.md"
INDEX = Path("research/data/generalist-exhibit-examples.sqlite")
METHODS = {
    "original": ask,
    "top_one_aligned": partial(joint, limit=1),
    "eight_upright": partial(joint, transpose=False),
    "eight_aligned": joint,
}


def cluster_effect(groups, unit):
    # Resample whole companies. Keep every report and both editions together.
    by_company = defaultdict(list)
    for r in groups:
        by_company[r[unit]].append(int(r["complete"]) - int(r["original"]))
    counts = np.array([len(v) for v in by_company.values()])
    deltas = np.array([sum(v) for v in by_company.values()])
    rng = np.random.default_rng(12035)
    ix = rng.integers(len(counts), size=(20000, len(counts)))
    draws = deltas[ix].sum(axis=1) / counts[ix].sum(axis=1)
    return {
        ("companies" if unit == "company" else "tables"): len(counts),
        "rescues": sum(r["complete"] and not r["original"] for r in groups),
        "spoils": sum(r["original"] and not r["complete"] for r in groups),
        "gain": float(deltas.sum() / counts.sum()),
        "interval": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def measure(split):
    start = time.perf_counter()
    pin = read(PIN)
    unit = "company"
    path = TRAINING if split == "training" else PANEL
    expected = pin["training_worlds" if split == "training" else "evaluation"]
    if split == "transfer":
        from scripts.generalist_exhibit_transfer import (
            DESIGN as TRANSFER_DESIGN,
        )
        from scripts.generalist_exhibit_transfer import (
            TRANSFER,
        )

        registered = read(ROOT / "exhibit-alignment-transfer.json")
        if registered["design"] != digest(TRANSFER_DESIGN):
            raise ValueError("Transfer registration differs")
        unit, path, expected = "sampling_unit", TRANSFER, registered["worlds"]
    previous = read(FOLDER / "retrieved-programs.json")
    if digest(path) != expected or digest(INDEX) != previous["index_sha256"]:
        raise ValueError("Different public cohort or search index")
    worlds = read(path)["worlds"]
    public = [
        {
            "id": f"{w['id']}/{f['edition']}/{f['query']}",
            "prompt": f["prompt"],
            "issuer": w[unit],
        }
        for w in worlds
        for f in w["forks"]
    ]
    if split == "development":
        if digest(REQUESTS) != pin["requests"]:
            raise ValueError("Request material changed")
        requests = read(REQUESTS)
        if [(r["id"], r["prompt"]) for r in public] != [
            (r["id"], r["prompt"]) for r in requests
        ]:
            raise ValueError("Public inputs differ")
    ready = time.perf_counter()
    source = open_index(INDEX)
    by_issuer = defaultdict(list)
    for r in public:
        by_issuer[r["issuer"]].append(r)
    raw = {name: {} for name in METHODS}
    try:
        for issuer, items in by_issuer.items():
            db = sqlite3.connect(":memory:") if split == "training" else source
            try:
                if db is not source:
                    source.backup(db)
                    db.execute(
                        "DELETE FROM examples WHERE substr(source,1,instr(source,'/')-1)=?",
                        (issuer,),
                    )
                    db.commit()
                for r in items:
                    # Alternate dispatch order to reduce systematic warm-cache bias.
                    names = (
                        list(METHODS)
                        if len(raw["original"]) % 2 == 0
                        else reversed(METHODS)
                    )
                    for name in names:
                        begin = time.perf_counter_ns()
                        value = METHODS[name](db, r["prompt"])
                        seconds = (time.perf_counter_ns() - begin) * 1e-9
                        if (
                            db is not source
                            and value.get("source", "").split("/")[0] == issuer
                        ):
                            raise ValueError(
                                "Retrieved a demonstration from the serving issuer"
                            )
                        raw[name][r["id"]] = {"delivery": value, "seconds": seconds}
            finally:
                if db is not source:
                    db.close()
    finally:
        source.close()
    if split == "development":
        for r in previous["predictions"]:
            if raw["original"][r["id"]]["delivery"] != r["delivery"]:
                raise ValueError(
                    "Original public service differs from frozen prediction"
                )
    reports = {}
    original = {}
    for name, records in raw.items():
        groups = []
        counts = Counter()
        for w in worlds:
            hits = []
            for f in w["forks"]:
                key = f"{w['id']}/{f['edition']}/{f['query']}"
                output = records[key]["delivery"]
                hit = correct(output["answer"], f["gold"], not f["query"])
                records[key]["correct"] = hit
                hits.append(hit)
                if split == "transfer" and (f["edition"], f["query"]) == (0, 0):
                    try:
                        delta = abs(
                            scalar(output["answer"]) - Decimal(w["publisher_answer"])
                        )
                        counts["original_at_published_precision"] += (
                            delta <= Decimal(w["precision"]) / 2
                        )
                    except ValueError:
                        pass
                counts[output["method"]] += 1
                counts["stable_correct" if f["query"] else "affected_correct"] += hit
                counts["transposed"] += output.get("transposed", False)
                counts["below_first_rank"] += output.get("rank", 1) > 1
            if name == "original":
                original[w["id"]] = all(hits)
            groups.append(
                {
                    "id": w["id"],
                    unit: w[unit],
                    "complete": all(hits),
                    "original": original[w["id"]],
                    "wording": w.get("question_origin", "publisher"),
                }
            )
        costs = [r["seconds"] for r in records.values()]
        effect = cluster_effect(groups, unit)
        median = float(np.median(costs))
        counts["complete"] = sum(r["complete"] for r in groups)
        reports[name] = {
            "counts": counts,
            "groups": groups,
            "paired": effect,
            "service_seconds": sum(costs),
            "median_seconds": median,
            "p95_seconds": float(np.quantile(costs, 0.95)),
            "passed": effect["gain"] >= 0.05
            and effect["interval"][0] > 0
            and median < 0.025,
        }
        if split == "transfer":
            usable = [g for g in groups if g["id"] not in registered["question_flags"]]
            reports[name]["source_review_sensitivity"] = {
                "worlds": len(usable),
                "complete": sum(g["complete"] for g in usable),
                "paired": cluster_effect(usable, unit),
            }
    total = time.perf_counter() - start
    save(
        FOLDER / ("heading-alignment-" + split + ".json"),
        {
            "design": digest(DESIGN),
            "split": split,
            "cohort": digest(path),
            "index_sha256": digest(INDEX),
            "index_bytes": INDEX.stat().st_size,
            "original_index_build_seconds": previous["build_seconds"],
            "setup_before_open_seconds": ready - start,
            "total_command_work_seconds": total,
            "reports": reports,
            "records": raw,
        },
    )
    for name, r in reports.items():
        print(
            split,
            name,
            r["counts"]["complete"],
            len(worlds),
            r["paired"],
            round(r["service_seconds"], 4),
        )
    if total > 120:
        raise RuntimeError("Study exceeded the registered CPU allowance")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["training", "development", "transfer"])
    measure(p.parse_args().split)
