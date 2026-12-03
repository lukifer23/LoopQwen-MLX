"""Reexecute the fixed retrieval graph with separately intervened cell bindings."""

import argparse
import json
from collections import Counter

from loopqwen.calculator_tool import execute
from loopqwen.exhibit_retrieval import SYMBOL, align, literal, open_index, table_query
from loopqwen.generalist_calculator import decimal_answer
from loopqwen.io import digest, read, save
from scripts.generalist_calculator_data import PANEL
from scripts.generalist_calculator_results import FOLDER, correct, paired
from scripts.generalist_exhibit_retrieval import INDEX, compile_example
from scripts.generalist_material import ROOT


def cell_roles(plan):
    return list(
        dict.fromkeys(
            tuple(a)
            for _, operands in plan["program"]
            for a in operands
            if isinstance(a, list)
        )
    )


def bindings(plan, table, question):
    try:
        rows = align(
            plan["rows"], [r[0] for r in table[1:]], plan["question"], question
        )
        cols = align(plan["cols"], table[0][1:], plan["question"], question)
    except ValueError:
        return None
    return [(rows[r], cols[c]) for r, c in cell_roles(plan)]


def intervention(plan, cells, table, original, *, keep_steps=False):
    roles = cell_roles(plan)
    if cells is None:
        return {"status": "unbound", "answer": original}
    if len(cells) != len(roles):
        return {"status": "different_arity", "answer": original}
    bound = dict(zip(roles, cells, strict=True))
    steps = []
    try:
        for op, args in plan["program"]:
            values = []
            for arg in args:
                if isinstance(arg, list):
                    r, c = bound[tuple(arg)]
                    values.append(literal(table[r][c]))
                else:
                    values.append(arg)
            steps.append(f"({values[0]}) {SYMBOL[op]} ({values[1]})")
        return {
            "status": "executed",
            "answer": decimal_answer(execute(steps)[-1]),
            **({"steps": steps} if keep_steps else {}),
        }
    except (ValueError, ArithmeticError, SyntaxError) as exc:
        return {"status": "invalid", "answer": "", "reason": str(exc)}


def main(aligned=False):
    p = FOLDER / (
        "heading-alignment-development.json" if aligned else "retrieved-programs.json"
    )
    raw = read(p)
    if digest(INDEX) != raw["index_sha256"]:
        raise ValueError("Different demonstration index")
    db = open_index(INDEX)
    plans = {
        k: json.loads(v) for k, v in db.execute("SELECT source,plan FROM examples")
    }
    db.close()
    worlds = read(PANEL)["worlds"]
    rows = []
    reports = {
        name: {} for name in ("deployed", "source_cells", "source_program", "both")
    }
    counts = {key: Counter() for key in reports}
    predictions = (
        raw["records"]["eight_aligned"]
        if aligned
        else {r["id"]: r for r in raw["predictions"]}
    )
    for w in worlds:
        _, _, gold = compile_example(w)
        gold = json.loads(gold)
        flags = {key: [] for key in reports}
        for f in w["forks"]:
            request_id = f"{w['id']}/{f['edition']}/{f['query']}"
            r = predictions[request_id]
            delivery = r["delivery"]
            original = delivery["answer"]
            if f["query"]:
                for key in reports:
                    flags[key].append(correct(original, f["gold"], False))
                continue
            table, q = table_query(f["prompt"])
            retrieved = plans[delivery["source"]]
            if aligned:
                # The frozen service records unique coordinates in operand first-use order.
                own = [tuple(map(int, k.split(","))) for k in delivery["evidence"]]
            else:
                own = bindings(retrieved, table, q)
            source = bindings(gold, table, q)
            row = {
                "id": request_id,
                "retrieved_source": delivery["source"],
                "public_selected_cells": own,
                "publisher_cells": source,
                "gold_answer": f["gold"],
                "conditions": {},
            }
            for key, plan, cells in (
                ("deployed", retrieved, own),
                ("source_cells", retrieved, source),
                ("source_program", gold, own),
                ("both", gold, source),
            ):
                o = intervention(plan, cells, table, original, keep_steps=aligned)
                if key == "deployed" and (
                    o["answer"] != original
                    or (aligned and o.get("steps") != delivery["steps"])
                ):
                    raise ValueError("The frozen delivery changed")
                hit = correct(o["answer"], f["gold"], True)
                if key == "both" and not hit:
                    raise ValueError(
                        "The supplied graph and cells missed the independent numeric target"
                    )
                flags[key].append(hit)
                counts[key].update([o["status"]])
                counts[key]["affected_correct"] += hit
                row["conditions"][key] = {**o, "correct": hit}
            rows.append(row)
        for key, by_company in reports.items():
            by_company[w["company"]] = all(flags[key])
    result = {
        "preregistration": digest(ROOT / "exhibit-boundaries.md"),
        "frozen_answers": digest(p),
        "counts": counts,
        "complete": {k: sum(v.values()) for k, v in reports.items()},
        "paired_vs_deployment": {
            k: paired(v, reports["deployed"])
            for k, v in reports.items()
            if k != "deployed"
        },
        "rows": rows,
    }
    save(
        FOLDER
        / (
            "aligned-program-interventions.json"
            if aligned
            else "retrieved-program-interventions.json"
        ),
        result,
    )
    print(result["complete"], counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--aligned", action="store_true")
    main(cli.parse_args().aligned)
