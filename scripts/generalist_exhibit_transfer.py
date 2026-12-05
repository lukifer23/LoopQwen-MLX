"""Build independently checked amended TAT-QA development tables for frozen exemplar readers."""

import argparse
import ast
import collections
import hashlib
import json
import math
import re
import sqlite3
from decimal import Decimal
from fractions import Fraction

from loopqwen.calculator_tool import execute
from loopqwen.exhibit_retrieval import public_lookup, table_query
from loopqwen.generalist_calculator import decimal_answer
from loopqwen.io import digest, read, save
from scripts.generalist_calculator_data import amended_cell
from scripts.generalist_calculator_results import FOLDER
from scripts.generalist_grounded_sources import conventional_factors
from scripts.generalist_material import EXT, ROOT, fingerprint
from scripts.report_calculation_material import scalar

SOURCE = EXT / "tatqa/tatqa_dataset_dev.json"
SOURCE_SHA = "8da095a819af6db3c14877c6df2d4d29960e41d1a63dd1fa853507bd2a616af5"
TRANSFER = FOLDER / "heading-transfer-worlds.json"
DESIGN = ROOT / "exhibit-alignment-transfer.md"


def build_world(record, q, db, *, edition_programs=None):
    if (
        q["answer_from"] != "table"
        or q["answer_type"] != "arithmetic"
        or q["rel_paragraphs"]
    ):
        raise ValueError("requires non-table evidence or non-arithmetic answer")
    table = record["table"]["table"]
    if (
        len(table) < 2
        or any(len(row) != len(table[0]) for row in table)
        or not all(h.strip() for h in table[0][1:])
        or len(set(table[0][1:])) != len(table[0][1:])
    ):
        raise ValueError("unusable first-row column names")
    if any(any(" | " in cell or "\n" in cell for cell in row) for row in table):
        raise ValueError("unsupported printed cell delimiter")
    cells = collections.defaultdict(list)
    labels = collections.Counter(r[0] for r in table[1:])
    for i, row in enumerate(table[1:], 1):
        for j, text in enumerate(row[1:], 1):
            try:
                value = scalar(text)
            except ValueError:
                continue
            cells[value].append((i, j))
    expr = (
        q["derivation"]
        .strip()
        .translate(str.maketrans({"−": "-", "×": "*", "÷": "/", ",": None}))
    )
    gold = scalar(q["answer"])
    precision = Decimal(1).scaleb(min(0, gold.as_tuple().exponent))
    value = execute([expr])[0]
    # Use the source precision, with the earlier TAT-QA tolerance of 0.006 as an upper bound.
    tol = min(Fraction(precision) / 2, Fraction("0.006"))
    if (
        q["scale"] == "percent"
        and abs(value - Fraction(gold)) > tol
        and abs(100 * value - Fraction(gold)) <= tol
    ):
        expr = "(" + expr + ") * 100"
        value *= 100
    if abs(value - Fraction(gold)) > tol:
        raise ValueError("publisher value disagreement")
    tree = ast.parse(expr, mode="eval")
    factors = conventional_factors(tree, q)
    bounds = []

    def bind(node):
        if isinstance(node, ast.BinOp):
            bind(node.left)
            bind(node.right)
            return
        raw = ast.get_source_segment(expr, node)
        if node in factors:
            return
        if not isinstance(node, (ast.Constant, ast.UnaryOp)):
            raise TypeError("unsupported source operand")
        value = Decimal(raw.replace(" ", ""))
        coords = cells.get(value, [])
        if len(coords) != 1 or not table[coords[0][0]][0].strip():
            raise ValueError("source operand lacks one labeled printed cell")
        bounds.append((node.col_offset, node.end_col_offset, coords[0]))

    bind(tree.body)
    if not bounds:
        raise ValueError("no bound cell")

    def cell_order(xy):
        return fingerprint(q["uid"] + str(xy))

    locations = sorted({xy for _, _, xy in bounds}, key=cell_order)
    neighbors = sorted(cells)
    symbols = []
    for i, j in locations:
        n = scalar(table[i][j])
        if not n:
            continue
        tick = Decimal(1).scaleb(min(0, n.as_tuple().exponent))
        for direction in (1, -1) if int(cell_order((i, j)), 16) % 2 else (-1, 1):
            delta = max(tick, (abs(n) * Decimal(".03")).quantize(tick))
            new = n + direction * delta
            if new * n <= 0 or any(
                min(n, new) <= v <= max(n, new) for v in neighbors if v != n
            ):
                continue
            change = amended_cell(table[i][j], n, new)
            symbols.append(((i, j), change))
    if not symbols:
        raise ValueError("no order-preserving amendment")
    for (i, j), new_text in symbols:
        bindings = [(s, e, (y, x)) for s, e, (y, x) in bounds]
        # SQLite gets bound parameters read from the rendered edition. A distinct
        # interpreter reads the expression with exact published decimal literals.
        parameterized = expr
        for s, e, _ in sorted(bindings, reverse=True):
            parameterized = parameterized[:s] + "?" + parameterized[e:]
        versions, answers, programs = [], [], []
        stable = sorted(
            (
                xy
                for coords in cells.values()
                for xy in coords
                if xy != (i, j)
                and table[xy[0]][0].strip()
                and labels[table[xy[0]][0]] == 1
            ),
            key=cell_order,
        )
        if not stable:
            raise ValueError("no unique stable heading")
        y, x = stable[0]
        followup = f'What number appears in row "{table[y][0]}" under "{table[0][x]}"?'
        for edition in (0, 1):
            printed = [list(row) for row in table]
            if edition:
                printed[i][j] = new_text
            text = "Use this exhibit as printed.\n" + "\n".join(
                " | ".join(row) for row in printed
            )
            loaded, _ = table_query(text + "\n\n" + followup)
            if (
                loaded != printed
                or public_lookup(text + "\n\n" + followup) != table[y][x]
            ):
                raise ValueError("public table or stable lookup differs")
            replacement = expr
            for s, e, (cy, cx) in sorted(bindings, reverse=True):
                replacement = (
                    replacement[:s]
                    + "("
                    + format(scalar(loaded[cy][cx]), "f")
                    + ")"
                    + replacement[e:]
                )
            amount = execute([replacement])[0]
            args = [
                float(scalar(loaded[cy][cx])) for _, _, (cy, cx) in sorted(bindings)
            ]
            independent = db.execute("SELECT " + parameterized, args).fetchone()[0]
            if independent is None or not math.isclose(
                float(amount), independent, rel_tol=1e-10, abs_tol=1e-9
            ):
                raise ValueError("independent edited execution differs")
            if not edition and amount != value:
                raise ValueError("original binding differs")
            programs.append(replacement)
            versions.append(text)
            answers.append(amount)
        if abs(answers[1] - answers[0]) <= max(
            Fraction(".0001"), Fraction(precision) / 2
        ):
            continue
        suffix = (
            " Give the numerical answer in "
            + (
                {"percent": "percentage points"}.get(q["scale"], q["scale"])
                or "the units requested"
            )
            + ". Give at least four decimal places for a non-integer result."
        )
        forks = []
        for edition, doc in enumerate(versions):
            for k, (question, target) in enumerate(
                (
                    (q["question"] + suffix, decimal_answer(answers[edition])),
                    (followup, str(scalar(table[y][x]))),
                )
            ):
                forks.append(
                    {
                        "edition": edition,
                        "query": k,
                        "prompt": doc + "\n\n" + question,
                        "gold": target,
                    }
                )
        if edition_programs is not None:
            edition_programs.extend(programs)
        return {
            "id": q["uid"],
            "table_id": record["table"]["uid"],
            "sampling_unit": hashlib.sha256(
                json.dumps(table, ensure_ascii=False).encode()
            ).hexdigest(),
            "publisher_answer": str(gold),
            "precision": str(precision),
            "expression": expr,
            "cells": [list(v) for v in locations],
            "edit": {"cell": [i, j], "before": table[i][j], "after": new_text},
            "forks": forks,
        }
    raise ValueError("ineffective amendment")


def enroll():
    if digest(SOURCE) != SOURCE_SHA:
        raise ValueError("Different TAT-QA dev release")
    reasons = collections.Counter()
    worlds = []
    seen = set()
    with sqlite3.connect(":memory:") as db:
        for record in read(SOURCE):
            for q in sorted(
                record["questions"],
                key=lambda r: fingerprint("heading-transfer/" + r["uid"]),
            ):
                try:
                    world = build_world(record, q, db)
                except (ValueError, TypeError, SyntaxError, ArithmeticError) as ex:
                    reasons[
                        type(ex).__name__ if not isinstance(ex, ValueError) else str(ex)
                    ] += 1
                    continue
                if world["sampling_unit"] in seen:
                    reasons["already enrolled table"] += 1
                else:
                    seen.add(world["sampling_unit"])
                    worlds.append(world)
                break
    if not worlds:
        raise ValueError("No usable tables")
    save(
        TRANSFER,
        {
            "design": digest(DESIGN),
            "source": SOURCE_SHA,
            "tables": len(read(SOURCE)),
            "attempted_question_rejections": reasons,
            "worlds": worlds,
        },
    )
    print(len(worlds), "tables", digest(TRANSFER), reasons)


def overlap():
    from scripts.generalist_exhibit_retrieval import TRAINING

    def normalized(text):
        return tuple(re.findall(r"\w+(?:[.,]\d+)*", text.casefold()))

    def parse(world):
        table, question = table_query(world["forks"][0]["prompt"])
        tokens = normalized(" ".join(" ".join(row) for row in table))
        return tokens, normalized(question)

    demos = [(w["id"], *parse(w)) for w in read(TRAINING)["worlds"]]
    tables, questions = {}, {}
    blocks = collections.defaultdict(set)
    for name, table, question in demos:
        tables.setdefault(table, []).append(name)
        questions.setdefault(question, []).append(name)
        for i in range(len(table) - 15):
            blocks[table[i : i + 16]].add(name)
    reports = read(FOLDER / "heading-alignment-transfer.json")["reports"]
    outcomes = {
        name: {r["id"]: r["complete"] for r in model["groups"]}
        for name, model in reports.items()
    }
    rows = []
    for w in read(TRANSFER)["worlds"]:
        table, question = parse(w)
        common = set().union(
            *(blocks.get(table[i : i + 16], set()) for i in range(len(table) - 15))
        )
        rows.append(
            {
                "id": w["id"],
                "exact_table": tables.get(table, []),
                "exact_question": questions.get(question, []),
                "shared_16_token_table_spans": sorted(common),
            }
        )
    clean = [
        r
        for r in rows
        if not (
            r["exact_table"] or r["exact_question"] or r["shared_16_token_table_spans"]
        )
    ]
    report = {
        "training": digest(TRAINING),
        "transfer": digest(TRANSFER),
        "index_examples": len(demos),
        "transfer_tables": len(rows),
        "without_any_match": len(clean),
        "complete_on_unmatched": {
            name: sum(byid[r["id"]] for r in clean) for name, byid in outcomes.items()
        },
        "rows": rows,
    }
    save(FOLDER / "heading-transfer-overlap.json", report)
    print({k: v for k, v in report.items() if k != "rows"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--overlap", action="store_true")
    if p.parse_args().overlap:
        overlap()
    else:
        enroll()
