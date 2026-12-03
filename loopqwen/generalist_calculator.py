"""Deliver an explicitly requested arithmetic action from a single completed reply."""

import json
import re
from decimal import Decimal, localcontext

from .calculator_tool import execute
from .tool_session import decode_action


def decimal_answer(value):
    with localcontext() as context:
        context.prec = 16
        text = format(Decimal(value.numerator) / Decimal(value.denominator), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def deliver(text, *, finished):
    # Ordinary JSON answers can be requested by the user. Only the calculator
    # namespace belongs to the installed action protocol.
    stripped = text.strip()
    try:
        obj = json.loads(stripped) if stripped.startswith("{") else None
    except ValueError:
        obj = None
    declared = isinstance(obj, dict) and obj.get("name") == "calculate"
    if not declared and not re.match(r'^\{\s*"name"\s*:\s*"calculate"', stripped):
        return {"status": "ordinary", "answer": text}
    if not finished:
        return {"status": "unfinished", "answer": ""}
    try:
        action = decode_action(stripped)
        if (
            action is None
            or action["name"] != "calculate"
            or set(action["arguments"]) != {"steps"}
        ):
            raise ValueError("Expected a calculate action with steps")
        steps = action["arguments"]["steps"]
        values = execute(steps)
    except (ValueError, TypeError, ArithmeticError, SyntaxError) as exc:
        return {"status": "invalid", "answer": "", "error": str(exc)}
    return {
        "status": "executed",
        "steps": steps,
        "values": list(map(str, values)),
        "answer": decimal_answer(values[-1]),
    }
