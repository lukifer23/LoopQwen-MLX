"""Recover numeric operands and committed arithmetic from the reader's own work."""

import ast
import re
from fractions import Fraction

from .calculator_tool import execute

NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\d{1,3}(?:,\d{3})+(?:\.\d+)?)"
AMOUNT = re.compile(
    rf"\$?({NUMBER})\s*(%|million|billion|thousand|dollars)?", re.IGNORECASE
)
ARITHMETIC = re.compile(
    rf"(\(?[\d\s.,()+*/-]+)\s*=\s*({NUMBER})\s*(%|million|billion|thousand|dollars)?",
    re.IGNORECASE,
)


def clean(line):
    return (
        line.strip()
        .removesuffix(".")
        .strip()
        .replace("−", "-")
        .replace("×", "*")
        .replace("÷", "/")
    )


def proposed(text, visible):
    """No reference, prompt, or model identity enters this decision."""
    work, sep, answer = text.partition("</think>")
    if not sep or answer.strip() != visible or not visible:
        return None
    equation = ARITHMETIC.fullmatch(clean(visible))
    if equation is None:
        claimed = AMOUNT.fullmatch(clean(visible))
        lines = work.strip().splitlines()
        if not claimed or not lines:
            return None
        equation = ARITHMETIC.fullmatch(clean(lines[-1]))
        if not equation or Fraction(claimed[1].replace(",", "")) != Fraction(
            equation[2].replace(",", "")
        ):
            return None
        # A unit on the equation must agree with the final unit. A bare
        # calculation followed by a unit-bearing amount uses the displayed units.
        if equation[3] and (claimed[2] or "").lower() != equation[3].lower():
            return None
        unit = claimed[2]
    else:
        unit = equation[3]
    expr = equation[1].strip()
    if not re.search(r"\d\s*\)?\s*[-+*/]", expr):
        return None
    if "," in re.sub(r"(?<![\d,])\d{1,3}(?:,\d{3})+(?![\d,])", "", expr):
        return None
    try:
        (value,) = execute([expr.replace(",", "")])
    except (ValueError, SyntaxError, ZeroDivisionError):
        return None
    # A ratio reported as a percentage needs the ratio-to-percent conversion.
    # Multiplication by 100 already at the root is in the displayed units.
    root = ast.parse(expr.replace(",", ""), mode="eval").body
    scaled = any(
        isinstance(n, ast.BinOp)
        and isinstance(n.op, ast.Mult)
        and any(
            isinstance(x, ast.Constant) and x.value == 100 for x in (n.left, n.right)
        )
        for n in ast.walk(root)
    )
    ratio_percent = (
        unit == "%"
        and isinstance(root, ast.BinOp)
        and isinstance(root.op, ast.Div)
        and not scaled
    )
    displayed = 100 * value if ratio_percent else value
    rhs = Fraction(equation[2].replace(",", ""))
    decimals = len(equation[2].partition(".")[2])
    # An integer ending is permitted to be rounded to its nearest unit.
    rounded = abs(displayed - rhs) <= Fraction(1, 2 * 10**decimals)
    return {
        "expression": expr,
        "claimed": equation[2],
        "exact": str(value),
        "unit": unit,
        "inferred_ratio_percent": ratio_percent,
        "displayed_value": str(round(displayed, decimals)),
        "rounding_compatible": rounded,
    }


def program_shape(steps):
    operands = []
    operations = []

    def visit(node, expression, sign=1):
        if isinstance(node, ast.Constant):
            operands.append(
                str(sign * Fraction(ast.get_source_segment(expression, node)))
            )
        elif isinstance(node, ast.UnaryOp):
            visit(
                node.operand,
                expression,
                -sign if isinstance(node.op, ast.USub) else sign,
            )
        elif isinstance(node, ast.BinOp):
            operations.append(type(node.op).__name__)
            visit(node.left, expression)
            visit(node.right, expression)

    for s in steps:
        visit(ast.parse(s, mode="eval").body, s)
    return sorted(operands), sorted(operations)
