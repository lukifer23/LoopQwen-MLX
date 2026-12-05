"""Reuse a grounded calculation for a single publicly observable numeric amendment."""

import ast
import hashlib
import json
import os
import tempfile
from fractions import Fraction
from pathlib import Path

from .calculator_tool import execute
from .exhibit_retrieval import literal, table_query
from .generalist_calculator import decimal_answer


def encoded(data):
    return json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode()


def key(revision, question, model, index, cap):
    return dict(
        version=1,
        revision=revision,
        question=question,
        model=model,
        index=index,
        cap=cap,
    )


def filename(directory, identity):
    return Path(directory) / (hashlib.sha256(encoded(identity)).hexdigest() + ".json")


def store(directory, identity, steps):
    answer = decimal_answer(execute(steps)[-1])
    payload = {"identity": identity, "steps": steps, "answer": answer}
    body = encoded(
        {"payload": payload, "sha256": hashlib.sha256(encoded(payload)).hexdigest()}
    )
    destination = filename(directory, identity)
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
        temp = Path(f.name)
    try:
        temp.write_bytes(body)
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)
    return len(body)


def restore(directory, identity):
    path = filename(directory, identity)
    try:
        body = path.read_bytes()
    except FileNotFoundError:
        return None
    record = json.loads(body)
    payload = record["payload"]
    if (
        payload["identity"] != identity
        or hashlib.sha256(encoded(payload)).hexdigest() != record["sha256"]
        or decimal_answer(execute(payload["steps"])[-1]) != payload["answer"]
    ):
        raise ValueError("Saved calculation failed identity or content verification")
    return payload["steps"], len(body)


def changed_literal(before, after):
    old, q = table_query(before)
    new, other = table_query(after)
    if (
        q != other
        or before.splitlines()[0] != after.splitlines()[0]
        or old[0] != new[0]
        or [r[0] for r in old] != [r[0] for r in new]
    ):
        return None
    edits = [
        (i, j)
        for i, row in enumerate(old)
        for j, value in enumerate(row)
        if value != new[i][j]
    ]
    if len(edits) != 1:
        return None
    i, j = edits[0]
    try:
        a, b = literal(old[i][j]), literal(new[i][j])
    except ValueError:
        return None
    if (
        ("$" in old[i][j]) != ("$" in new[i][j])
        or Fraction(a) == Fraction(b)
        or abs(Fraction(a)) in {0, 1, 2, 10, 100}
    ):
        return None
    occurrences = 0
    for row in old[1:]:
        for cell in row[1:]:
            try:
                occurrences += Fraction(literal(cell)) == Fraction(a)
            except ValueError:
                pass
    if occurrences != 1:
        return None
    return (i, j), a, b


def rebind(before, after, steps):
    changed = changed_literal(before, after)
    if changed is None:
        return None
    cell, old, new = changed
    replaced = 0
    result = []
    for step in steps:
        step = step.strip()
        if not step.isascii() or len(step.splitlines()) != 1:
            return None
        spans = []

        def visit(node):
            if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
                raw = ast.get_source_segment(step, node.operand)
                value = Fraction(raw) * (-1 if isinstance(node.op, ast.USub) else 1)
            elif isinstance(node, ast.Constant):
                value = Fraction(ast.get_source_segment(step, node))
            else:
                for child in ast.iter_child_nodes(node):
                    visit(child)
                return
            if value == Fraction(old):
                spans.append((node.col_offset, node.end_col_offset))

        visit(ast.parse(step, mode="eval"))
        replaced += len(spans)
        for start, end in sorted(spans, reverse=True):
            step = step[:start] + "(" + new + ")" + step[end:]
        result.append(step)
    if not replaced:
        return None
    try:
        answer = decimal_answer(execute(result)[-1])
    except (ValueError, ArithmeticError, SyntaxError):
        return None
    return dict(
        cell=cell, old=old, new=new, replacements=replaced, steps=result, answer=answer
    )
