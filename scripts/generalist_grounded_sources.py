"""Measure which sampled work targets can be copied and which report operands identify table cells."""

import ast
from collections import Counter, defaultdict
from fractions import Fraction

from mlx_lm.tokenizer_utils import load

from loopqwen.calculator_tool import execute
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_grounded_work import FOLDER, corpus
from scripts.generalist_material import EXT, fingerprint
from scripts.generalist_trajectory_fit import positions_by_part
from scripts.report_calculation_material import scalar


def copy_positions(prompt, work, width=5):
    windows = {tuple(prompt[i : i + width]) for i in range(len(prompt) - width + 1)}
    supported = set()
    for i in range(len(work) - width + 1):
        if tuple(work[i : i + width]) in windows:
            supported.update(range(i, i + width))
    return supported


def conventional_factors(program, question):
    factors = {}
    root = program.body
    if (
        question["scale"] == "percent"
        and isinstance(root, ast.BinOp)
        and isinstance(root.op, ast.Mult)
    ):
        for node, rest in ((root.left, root.right), (root.right, root.left)):
            if isinstance(node, ast.Constant) and node.value == 100:
                factors[node] = "percent conversion"
                root = rest
                break
    if (
        any(w in question["question"].lower().split() for w in ("average", "mean"))
        and isinstance(root, ast.BinOp)
        and isinstance(root.op, ast.Div)
        and isinstance(root.right, ast.Constant)
    ):
        terms = list(ast.walk(root.left))
        binary = [n for n in terms if isinstance(n, ast.BinOp)]
        if (
            binary
            and all(isinstance(n.op, ast.Add) for n in binary)
            and root.right.value == len(binary) + 1
        ):
            factors[root.right] = "number of additive terms"
    return factors


def cell_status(places):
    if places and all(len(v) == 1 for v in places.values()):
        return "all_unique_whole_cells"
    if places and all(places.values()):
        return "all_present_ambiguous_cells"
    return "contains_noncell_literal"


def report_operands(row, pub, text, question):
    table = pub["table"]["table"]
    rendered = "\n".join(" | ".join(map(str, line)) for line in table)
    matching = [
        q
        for q in pub["questions"]
        if fingerprint(rendered + "\n\n" + q["question"]) == row["prompt_hash"]
    ]
    if len(matching) != 1 or matching[0]["question"].strip() not in question:
        raise ValueError("Question differs from its upstream source")
    q = matching[0]
    expression, sep, output = text.rpartition(" = ")
    if not sep or str(q["answer"]) != output.strip():
        raise ValueError(
            "The retained work does not reproduce the publisher's final value"
        )
    program = ast.parse(expression.strip(), mode="eval")
    literals = {
        node: abs(Fraction(ast.get_source_segment(expression.strip(), node)))
        for node in ast.walk(program)
        if isinstance(node, ast.Constant)
    }
    cells = defaultdict(list)
    for i, line in enumerate(table):
        for j, cell in enumerate(line):
            try:
                amount = abs(Fraction(scalar(cell)))
            except ValueError:
                continue
            cells[amount].append([i, j])
    places = {str(x): cells[x] for x in sorted(set(literals.values()))}
    factors = conventional_factors(program, q)
    remaining = {str(v): cells[v] for n, v in literals.items() if n not in factors}
    verified = execute([expression.strip()])[0]
    if abs(verified - Fraction(str(q["answer"]))) > Fraction("0.006"):
        raise ValueError(
            "A retained training expression fails its original arithmetic check"
        )
    return {
        "source": row["source_id"],
        "question": q["question"],
        "expression": expression,
        "published": str(q["answer"]),
        "checked": str(verified),
        "literal_cell_coordinates": places,
        "cell_status": cell_status(places),
        "conventional_factors": [
            {"column": n.col_offset, "value": str(literals[n]), "role": role}
            for n, role in factors.items()
        ],
        "remaining_cell_status": cell_status(remaining),
        "operators": sum(isinstance(n, ast.BinOp) for n in ast.walk(program)),
    }


def audit():
    rows, pin = corpus(12031)
    path = EXT / "tatqa/tatqa_dataset_train.json"
    if digest(path) != pin["source_files"][str(path)]:
        raise ValueError("Unpinned report training release")
    published = {r["table"]["uid"]: r for r in read(path)}
    tok = load(local_snapshot())
    findings = []
    summaries = {}
    families = defaultdict(Counter)
    reports = Counter()
    adjusted = Counter()
    for step, row in enumerate(rows[:2048], 1):
        family = row["family"]
        totals = families[family]
        totals["examples"] += 1
        if row["boundary"] is not None:
            prompt, work = row["p"], row["a"][: row["boundary"]]
            work_positions, _ = positions_by_part(row)
            copied = copy_positions(prompt, work)
            n = sum(i in copied for i in work_positions)
            totals.update(sampled_work=len(work_positions), sampled_in_copied_spans=n)
            if family == "report-arithmetic":
                detail = report_operands(
                    row,
                    published[row["source_id"]],
                    tok.decode(work).strip(),
                    tok.decode(prompt),
                )
                reports[detail["cell_status"]] += 1
                adjusted[detail["remaining_cell_status"]] += 1
                findings.append({"update": step, **detail})
        if step in (512, 2048):
            summaries[step] = {
                "families": {k: dict(v) for k, v in families.items()},
                "reports": dict(reports),
                "reports_after_conventional_factors": dict(adjusted),
            }
    save(
        FOLDER / "source-support.json",
        {
            "training": pin["sha256"],
            "publisher": digest(path),
            "windows": 5,
            "summaries": summaries,
            "reports": findings,
            "scope": "Previously enrolled training data only. A match requires identical tokens in the same order in the public input. Whole-cell matches compare absolute printed numbers and include header cells. Repeated magnitudes can be ambiguous. Constants for arithmetic or units and non-scalar cells can produce missing matches. Coordinates establish literal availability, not the semantic correctness of a selected row, year, operation or sign.",
        },
    )
    print(summaries[512]["reports"], summaries[2048]["reports"])


if __name__ == "__main__":
    audit()
