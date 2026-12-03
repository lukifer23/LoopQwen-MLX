"""Verify a completed scalar against an explicit equality in the model's own work."""

import re
from decimal import Decimal
from fractions import Fraction

from .calculator_tool import execute
from .generalist_calculator import decimal_answer

NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
SCALAR = re.compile(rf"(\$?)\s*({NUMBER})\s*(%?)")
EXPRESSION = re.compile(r"([\d.,$()*/×÷+−\- \t]+)$")
NORMALIZE = str.maketrans({"×": "*", "÷": "/", "−": "-", "$": "", ",": ""})


def check(text, finished):
    work, boundary, visible = text.partition("</think>")
    answer = visible.strip()
    if not finished or not boundary:
        return answer, None
    final = SCALAR.fullmatch(answer)
    if final is None or "=" not in work:
        return answer, None
    left, rhs = work.rsplit("=", 1)
    right = SCALAR.match(rhs.lstrip())
    if right is None or re.match(r"[eE][+-]?\d", rhs.lstrip()[right.end() :]):
        return answer, None
    remainder = rhs.lstrip()[right.end() :].lstrip()
    if remainder.startswith(
        ("/", "*", "×", "÷", "+", "-", "−", "^", "=", ",", "%")
    ) or re.match(r"\.\d", remainder):
        return answer, None
    before = left.rsplit("\n", 1)[-1]
    match = EXPRESSION.search(before)
    if match is None:
        return answer, None
    prefix = before[: match.start()]
    expression = match[1].strip()
    if (
        not expression
        or expression[0] in "+*/×÷"
        or prefix.rstrip().endswith(("^", "=", "%", "/", "*", "_", "\\"))
    ):
        return answer, None
    if prefix and prefix[-1].isalnum() and not match[1][0].isspace():
        return answer, None
    if re.search(r"\d,|,\d", expression) and any(
        "," in num and not re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", num)
        for num in re.findall(r"\d[\d,.]*", expression)
    ):
        return answer, None
    exp = expression.translate(NORMALIZE)
    if re.search(r"[\d)]\s*[+*/-]", exp) is None:
        return answer, None
    claimed = Decimal(right[2].replace(",", ""))
    if Fraction(claimed) != Fraction(final[2].replace(",", "")):
        return answer, None
    try:
        actual = execute([exp])[0]
    except (ValueError, ArithmeticError, SyntaxError):
        return answer, None
    tolerance = Fraction(10) ** claimed.as_tuple().exponent / 2
    if abs(actual - Fraction(claimed)) <= tolerance:
        return answer, None
    checked = final[1] + decimal_answer(actual) + final[3]
    return checked, {
        "expression": expression,
        "stated": right[2],
        "computed": str(actual),
        "original": answer,
    }
