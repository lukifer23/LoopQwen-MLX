"""Audit the dependency trees of executed answers against the source expressions."""

import ast
from collections import Counter
from fractions import Fraction

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import FOLDER as EXHIBITS
from scripts.generalist_calculator_results import PANEL
from scripts.generalist_decision_results import HARD
from scripts.generalist_decision_teacher import ARCHIVE, ARMS, FOLDER, TEACHER


def expression(steps):
    """Expand step references, keeping signed decimal literals and operand order."""
    bindings = {}

    def visit(node, source):
        if isinstance(node, ast.Constant):
            return ("number", str(Fraction(ast.get_source_segment(source, node))))
        if isinstance(node, ast.Name):
            return bindings[node.id]
        if isinstance(node, ast.UnaryOp):
            child = visit(node.operand, source)
            if isinstance(node.op, ast.UAdd):
                return child
            if not isinstance(node.op, ast.USub):
                raise TypeError(source)
            if child[0] == "number":
                return ("number", str(-Fraction(child[1])))
            return ("negate", child)
        if isinstance(node, ast.BinOp):
            operands = [visit(child, source) for child in (node.left, node.right)]
            if isinstance(node.op, (ast.Add, ast.Mult)):
                operands.sort()
            return (type(node.op).__name__, *operands)
        raise ValueError(source)

    for index, step in enumerate(steps, 1):
        if "=" in step:
            step = step.split("=")[0].strip()
        bindings[f"r{index}"] = visit(ast.parse(step, mode="eval").body, step)
    return bindings[f"r{len(steps)}"]


def audit_teacher():
    refs = {
        (w["id"], f["edition"]): f["steps"]
        for w in read(ARCHIVE)["worlds"]
        for f in w["forks"]
        if f["query"] == 0
    }
    comparisons = []
    for p in sorted((FOLDER / "teacher").glob("*.json")):
        for r in read(p)["rows"]:
            if r["family"] != "edited-report":
                continue
            gold = refs[r["source"], r["edition"]]
            pred = r["answer"].get("steps")
            same = bool(pred) and expression(pred) == expression(gold)
            comparisons.append(
                {
                    "key": r["key"],
                    "accepted": r["accepted"],
                    "identical_expression": same,
                    "predicted_steps": pred,
                    "reference_steps": gold,
                }
            )
    if len(comparisons) != 64:
        raise ValueError("Missing training calculations")
    return comparisons


def audit_service(arm):
    source = EXHIBITS / "exhibits" / (arm + ".json")
    refs = {
        f"{w['id']}/{f['edition']}/{f['query']}": f
        for w in read(PANEL)["worlds"]
        for f in w["forks"]
    }
    counts = Counter()
    disagreements = []
    for r in read(source)["rows"]:
        f = refs[r["id"]]
        if f["query"]:
            counts["stable_correct"] += r["correct"]
            continue
        counts["affected_correct"] += r["correct"]
        s = r["delivery"]["status"]
        counts[s] += 1
        if s == "executed":
            same = expression(r["delivery"]["steps"]) == expression(f["steps"])
            counts["identical_expression"] += same
            if same and not r["correct"]:
                raise ValueError(r["id"])
            if not same and r["correct"]:
                disagreements.append(
                    {"id": r["id"], "answer": r["delivery"], "reference": f["steps"]}
                )
    return {
        "counts": counts,
        "other_expressions_with_correct_answer": disagreements,
        "source": digest(source),
    }


def main():
    training = audit_teacher()
    arms = {arm: audit_service(arm) for arm in ("base", TEACHER, *HARD, *ARMS)}
    save(
        FOLDER / "programs.json",
        {
            "training": training,
            "arms": arms,
            "scope": "Exact expanded expression equality, permitting swapped children of addition and multiplication. A different expression can be algebraically equivalent. Equal-valued source cells cannot be distinguished by numerical operands alone.",
        },
    )


if __name__ == "__main__":
    main()
