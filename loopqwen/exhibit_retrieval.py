"""Source-open retrieval and execution of worked table examples."""

import argparse
import json
import math
import re
import sqlite3
import time
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from .calculator_tool import execute
from .generalist_calculator import decimal_answer

YEARS = re.compile(r"(?:19|20)\d{2}")
STOP = {
    "a",
    "about",
    "all",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "did",
    "does",
    "for",
    "from",
    "give",
    "how",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "what",
    "which",
    "with",
}
SYMBOL = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/"}


def table_query(prompt):
    doc, question = prompt.rsplit("\n\n", 1)
    table = [line.split(" | ") for line in doc.splitlines()[1:]]
    if (
        len(table) < 2
        or len(table[0]) < 2
        or any(len(r) != len(table[0]) for r in table)
    ):
        raise ValueError(
            "Expected a caption followed by a rectangular pipe-delimited exhibit"
        )
    return table, question.partition(" Give the numerical answer")[0]


def public_lookup(prompt):
    table, question = table_query(prompt)
    names = re.fullmatch(r'What number appears in row "(.*)" under "(.*)"\?', question)
    if names is None:
        return None
    cells = [
        row[j]
        for row in table[1:]
        if row[0] == names[1]
        for j, col in enumerate(table[0])
        if col == names[2]
    ]
    return cells[0] if len(cells) == 1 else None


def literal(raw):
    text = raw.strip().replace(",", "").replace("$", "").strip()
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1].strip()
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", text):
        raise ValueError("Selected cell does not contain a scalar amount")
    return format(Decimal(text), "f")


def terms(text, question):
    years = sorted({int(y) for y in YEARS.findall(question)})

    def year(match):
        value = int(match[0])
        if value in years:
            return " yearrank" + str(years.index(value)) + " "
        if years:
            delta = value - min(years, key=lambda x: abs(x - value))
            return f" year{'prior' if delta < 0 else 'later'}{abs(delta)} "
        return match[0]

    return set(re.findall(r"[a-z0-9]+", YEARS.sub(year, text.lower()))) - STOP


def similarity(a, b):
    return len(a & b) / len(a | b) if a or b else 0.0


def align(worked, target, original_question, question):
    # At most the distinct operand coordinates in the few-step source program.
    # Exact small-side assignment also detects tied optimal bindings.
    if len(worked) > len(target):
        raise ValueError("Insufficient target headings")
    before = terms(original_question, original_question)
    after = terms(question, question)
    scores = []
    for role in worked:
        label = terms(role["label"], original_question)
        used = label & before
        scores.append([])
        for j, heading in enumerate(target):
            other = terms(heading, question)
            overlap = other & after
            score = (
                4 * similarity(label, other)
                + 2 * similarity(used, overlap)
                + (bool(used) == bool(overlap))
                + 0.25 * (1 - abs(role["position"] - j / max(1, len(target) - 1)))
            )
            scores[-1].append(score)
    return distinct_assignment(scores)[0]


def distinct_assignment(scores):
    """Maximize total heading compatibility, rejecting an ambiguous assignment."""
    if not scores or not scores[0] or len(scores) > len(scores[0]):
        raise ValueError("Insufficient target headings")
    empty = (-1,) * len(scores)
    states = {0: (0.0, empty, 1)}
    for col in range(len(scores[0])):
        nxt = dict(states)
        for mask, (score, path, count) in states.items():
            for i in range(len(scores)):
                bit = 1 << i
                if mask & bit:
                    continue
                choice = score + scores[i][col]
                key = mask | bit
                best, prior, n = nxt.get(key, (-math.inf, empty, 0))
                if choice > best + 1e-10:
                    nxt[key] = choice, path[:i] + (col + 1,) + path[i + 1 :], count
                elif abs(choice - best) <= 1e-10:
                    nxt[key] = best, prior, min(2, n + count)
        states = nxt
    value, mapping, count = states[(1 << len(scores)) - 1]
    if count != 1:
        raise ValueError("Tied heading assignments")
    return mapping, value


def ask(db, prompt):
    table, question = table_query(prompt)
    visible = public_lookup(prompt)
    if visible is not None:
        return {"method": "named-cell", "answer": visible}
    words = sorted(terms(question, question))
    search = " OR ".join('"' + w + '"' for w in words)
    hit = (
        db.execute(
            "SELECT source, plan FROM examples WHERE examples MATCH ? ORDER BY bm25(examples), rowid LIMIT 1",
            (search,),
        ).fetchone()
        if search
        else None
    )
    if hit is None:
        return {
            "method": "abstain",
            "reason": "No matching worked question",
            "answer": "",
        }
    source, plan = hit[0], json.loads(hit[1])
    try:
        rows = align(
            plan["rows"], [r[0] for r in table[1:]], plan["question"], question
        )
        cols = align(plan["cols"], table[0][1:], plan["question"], question)
    except ValueError as exc:
        return {
            "method": "abstain",
            "source": source,
            "evidence": {},
            "steps": [],
            "reason": str(exc),
            "answer": "",
        }
    return execute_bound(table, plan, source, rows, cols)


def execute_bound(table, plan, source, rows, cols, *, transpose=False):
    evidence = {}
    steps = []
    try:
        for op, args in plan["program"]:
            operands = []
            for arg in args:
                if isinstance(arg, list):
                    r, c = rows[arg[0]], cols[arg[1]]
                    if transpose:
                        r, c = c, r
                    evidence[f"{r},{c}"] = [table[r][0], table[0][c], table[r][c]]
                    operands.append(literal(table[r][c]))
                else:
                    operands.append(arg)
            steps.append(f"({operands[0]}) {SYMBOL[op]} ({operands[1]})")
        result = decimal_answer(execute(steps)[-1])
    except (ValueError, ArithmeticError, SyntaxError) as exc:
        return {
            "method": "abstain",
            "source": source,
            "evidence": evidence,
            "steps": steps,
            "reason": str(exc),
            "answer": "",
        }
    return {
        "method": "executed",
        "answer": result,
        "source": source,
        "steps": steps,
        "evidence": evidence,
    }


def report_exhibit(prompt):
    """Extract a single contiguous printed table and its public question."""
    if "\n\n" not in prompt:
        return None
    document, question = prompt.rsplit("\n\n", 1)
    blocks = []
    active = []
    for line in [*document.splitlines(), ""]:
        if " | " in line:
            active.append(line)
        elif active:
            blocks.append(active)
            active = []
    if len(blocks) != 1 or len(blocks[0]) < 2:
        return None
    return "Use this exhibit as printed.\n" + "\n".join(blocks[0]) + "\n\n" + question


def route_report(db, prompt, *, reader=ask):
    """Try the single public table in a longer report without consulting source metadata."""
    text = report_exhibit(prompt)
    if text is None:
        return None
    try:
        result = reader(db, text)
    except ValueError:
        return None
    if result["method"] not in {"executed", "named-cell"}:
        return None
    if result["method"] == "named-cell":
        return {**result, "question_overlap": 1.0}
    row = db.execute(
        "SELECT plan FROM examples WHERE source=?", (result["source"],)
    ).fetchone()
    original = json.loads(row[0])["question"]
    q = table_query(text)[1]
    return {
        **result,
        "question_overlap": similarity(terms(q, q), terms(original, original)),
    }


def open_index(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)


def read_revisions(store, revisions, question, index, *, reader=ask):
    from .io import digest
    from .procedure_cli import artifact

    start = time.perf_counter()
    index_sha = digest(index)
    results = []
    with closing(open_index(index)) as db:
        sources, design = db.execute(
            "SELECT sources,design FROM registration"
        ).fetchone()
        ready = time.perf_counter()
        for rev in revisions:
            begin = time.perf_counter()
            doc, size = artifact(store, rev)
            answer = reader(db, doc["text"].rstrip("\r\n") + "\n\n" + question)
            results.append(
                {
                    "revision": rev,
                    "artifact_bytes": size,
                    "delivery": answer,
                    "index_sha256": index_sha,
                    "index_bytes": index.stat().st_size,
                    "training_examples_sha256": sources,
                    "design_sha256": design,
                    "shared_index_open_and_hash_seconds": ready - start,
                    "restore_and_query_seconds": time.perf_counter() - begin,
                }
            )
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("index", type=Path)
    cli.add_argument("prompt", type=Path)
    args = cli.parse_args()
    with open_index(args.index) as conn:
        print(json.dumps(ask(conn, args.prompt.read_text()), indent=2))
