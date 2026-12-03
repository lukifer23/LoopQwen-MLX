"""Execute the model's own final arithmetic when its displayed answer commits to that equation."""

import argparse
import ast
import re
from collections import Counter
from fractions import Fraction

from loopqwen.calculator_tool import execute
from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_score import grade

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


def audit(arm):
    pin = read(ROOT / "panels.json")["splits"]["development"]["sha256"]
    src = DATA / "development.json"
    if digest(src) != pin:
        raise ValueError(src)
    cohort = {
        r["id"]: r
        for r in read(src)
        if r["family"] in {"financial-reports", "grade-school-math"}
    }
    generated = {}
    hashes = {}
    for path in sorted(
        (OUT / "generation/development/thinking/batch-8" / arm).glob("*.json")
    ):
        b = read(path)
        if b["identity"]["cohort"] != pin:
            raise ValueError(path)
        hashes[path.name] = digest(path)
        for r in b["rows"]:
            if r["id"] in cohort:
                if r["id"] in generated:
                    raise ValueError(r["id"])
                generated[r["id"]] = r
    if generated.keys() != cohort.keys():
        raise ValueError("Incomplete numeric cohorts")
    counts = Counter()
    rows = []
    for key, q in cohort.items():
        r = generated[key]
        yes = bool(grade(q, r["visible"]) and not r["capped"])
        eq = proposed(r["text"], r["visible"]) if not r["capped"] else None
        correct = yes
        if eq and not eq["rounding_compatible"]:
            amount = float(Fraction(eq["displayed_value"]))
            revised = format(amount, ".12f").rstrip("0").rstrip(".") or "0"
            revised += " " + (eq["unit"] or "")
            correct = grade(q, revised)
        counts.update(
            {
                "requests": 1,
                "original": yes,
                "completes_with_supported_equation": eq is not None,
                "arithmetic_outside_rounding": bool(
                    eq and not eq["rounding_compatible"]
                ),
                "rescued": correct and not yes,
                "spoiled": yes and not correct,
                "revised_correct": correct,
            }
        )
        rows.append(
            {
                "id": key,
                "completed": not r["capped"],
                "original": yes,
                "equation": eq,
                "revised": correct,
            }
        )
    save(
        OUT / "calculation-audit" / (arm + ".json"),
        {
            "scope": "Post hoc development diagnostic. Use only a completed visible equation or a standalone amount agreeing with the final hidden equation. Treat a top-level ratio with a percent sign as a fraction to be converted to percent. Round to the model's displayed places. Replace the amount only when the discrepancy exceeds half the last displayed unit. Preserve original delivery elsewhere. Primary exact numeric scorer ignores unit text. No inference-speed or deployed-model claim.",
            "panel": pin,
            "raw": hashes,
            "summary": dict(counts),
            "rows": rows,
        },
    )
    print(arm, dict(counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+")
    for name in p.parse_args().arms:
        audit(name)
