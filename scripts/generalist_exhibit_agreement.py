"""Adjudicate two public-source selectors against the native and retrieved calculations."""

import argparse
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

from loopqwen.exhibit_agreement import decide
from loopqwen.exhibit_retrieval import open_index
from loopqwen.io import digest, read, save
from scripts.generalist_calculator_data import REQUESTS
from scripts.generalist_calculator_results import (
    ACTORS,
    FOLDER,
    correct,
    paired,
)
from scripts.generalist_exhibit_retrieval import INDEX

DESIGN = Path("research/diagnostics/generalist/exhibit-agreement.md")


def measure(arm, transfer):
    from scripts import generalist_calculator_transfer as cross

    split, unit, public = (
        (cross.SPLIT, "sampling_unit", cross.PUBLIC)
        if transfer
        else ("exhibits", "company", REQUESTS)
    )
    score_file = FOLDER / split / (arm + ".json")
    scored = read(score_file)
    aligned_file = FOLDER / (
        "heading-alignment-transfer.json"
        if transfer
        else "heading-alignment-development.json"
    )
    published = {
        r[unit]: r["complete"]
        for r in read(aligned_file)["reports"]["eight_aligned"]["groups"]
    }
    inputs = {
        str(p): digest(p) for p in (INDEX, public, score_file, aligned_file, DESIGN)
    }
    idx = read(FOLDER / "retrieved-programs.json")
    pin = read(cross.PIN)["sha256"] if transfer else idx["public_queries"]
    if digest(public) != pin or digest(INDEX) != idx["index_sha256"]:
        raise ValueError("Public cohort or worked-program index changed")
    raw = []
    for name, sha in sorted(scored["raw"].items()):
        path = Path(name)
        if digest(path) != sha:
            raise ValueError(path)
        raw.extend(read(path)["rows"])
    rows = []
    groups = {}
    counts = Counter()
    opened = time.perf_counter()
    with closing(open_index(INDEX)) as db:
        restore_seconds = time.perf_counter() - opened
        for query, gen, sc in zip(read(public), raw, scored["rows"], strict=True):
            key = query["id"]
            if (
                key != gen["id"]
                or key != sc["id"]
                or gen["visible"] != sc["assistant_visible"]
            ):
                raise ValueError("Unmatched public request and reply")
            row = decide(db, query["prompt"], gen, sc["delivery"])
            affected = key.endswith("/0")
            flags = {
                name: correct(value, sc["gold"], affected)
                for name, value in row["choices"].items()
            }
            if flags["native"] != sc["correct"]:
                raise ValueError("Native score drift")
            flags["oracle"] = flags["retrieved"] or (
                row["native_plan"] is not None
                and correct(row["native_plan"]["value"], sc["gold"], affected)
            )
            groups.setdefault(sc[unit], []).append(flags)
            counts.update(
                proposed=int(row["native_plan"] is not None),
                grounded=int(row["grounded"]),
                agreement=int(row["agreement"]),
                checked=int(row["checked_proof"] is not None),
            )
            rows.append(
                {"id": key, "unit": sc[unit], "gold": sc["gold"], "flags": flags, **row}
            )
    names = rows[0]["flags"]
    complete = {
        k: {u: all(f[k] for f in fs) for u, fs in groups.items()} for k in names
    }
    if (
        complete["retrieved"] != published
        or complete["native"] != scored["complete"]
        or any(len(fs) != 4 for fs in groups.values())
    ):
        raise ValueError("Historical complete-group outcomes differ")
    effects = {
        k: paired(complete[k], complete["retrieved"])
        for k in ["grounded", "agreement", "oracle"]
    }
    effects["checked_vs_native"] = paired(complete["checked"], complete["native"])
    elapsed = {
        k: sum(r[k] for r in rows) / 1e9 for k in ("retrieval_ns", "decision_ns")
    }
    total = (
        scored["service_plus_delivery_seconds"]
        + restore_seconds
        + sum(elapsed.values())
    )
    result = {
        "inputs": inputs,
        "rows": rows,
        "counts": counts,
        "complete": {k: sum(v.values()) for k, v in complete.items()},
        "requests_correct": {k: sum(r["flags"][k] for r in rows) for k in names},
        "effects": effects,
        "cost": {
            "index_bytes": INDEX.stat().st_size,
            "index_build_seconds": idx["build_seconds"],
            "restore_seconds": restore_seconds,
            "retrieval_seconds": elapsed["retrieval_ns"],
            "decision_seconds": elapsed["decision_ns"],
            "native_plus_delivery_seconds": scored["service_plus_delivery_seconds"],
            "replay_plus_native_seconds": total,
        },
        "scope": "One development replay per request, both predictors charged. Oracle can see target correctness. Eligibility of operands in the source does not certify interpretation. One unit per company or transfer table.",
    }
    save(FOLDER / "agreement" / split / (arm + ".json"), result)
    print(arm, split, result["complete"], counts, round(total, 3))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ACTORS)
    p.add_argument("--transfer", action="store_true")
    args = p.parse_args()
    measure(args.arm, args.transfer)
