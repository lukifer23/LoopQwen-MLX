"""Execute a reviewer-supplied public calculation and compare it with echoing a return."""

import re
from collections import Counter
from fractions import Fraction
from pathlib import Path
from time import perf_counter_ns

from loopqwen.calculator_tool import execute
from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.report_calculation_material import OPERATORS, scalar

MARKER = "\nA reviewer identified this calculation: "
RETURN = re.compile(
    r"Calculator return in (percentage points|the requested units): (.+)\."
)


def operand(token):
    if re.fullmatch(r"#\d+", token):
        return "r" + str(int(token[1:]) + 1)
    raw = token.removeprefix("const_")
    if token.startswith("const_m"):
        raw = "-" + raw[1:]
    value = Fraction(scalar(raw))
    if raw.endswith("%"):
        value /= 100
    return str(value)


def public_answers(prompt):
    evidence, rest = prompt.rsplit(MARKER, 1)
    program, reply = rest.split(".\n", 1)
    match = RETURN.fullmatch(reply)
    if match is None:
        raise ValueError("Missing public return or unit")
    echo = Fraction(match[2])
    calls = re.findall(r"(\w+)\(([^()]+), ([^()]+)\)", program)
    if ", ".join(f"{op}({a}, {b})" for op, a, b in calls) != program:
        raise ValueError("Unparsed public program")
    steps = []
    for op, a, b in calls:
        if op == "table_average" and b == "none":
            passage = evidence.rsplit("\n\n", 1)[0]
            cells = re.findall(
                rf"\b{re.escape(a)} of (\d{{4}}) is (.+?)\s*;", passage, re.IGNORECASE
            )
            if not cells or len({year for year, _ in cells}) != len(cells):
                raise ValueError("Missing or ambiguous public table row")
            values = [str(Fraction(scalar(cell))) for _, cell in cells]
            steps.append("(" + "+".join(values) + ")/" + str(len(values)))
        else:
            steps.append(f"({operand(a)}){OPERATORS[op]}({operand(b)})")
    recomputed = execute(steps)[-1]
    if match[1] == "percentage points":
        recomputed *= 100
    return echo, recomputed, steps


def measure():
    pin = read(ROOT / "finance-interventions.json")
    cohort = DATA / "finance-interventions.json"
    if digest(cohort) != pin["sha256"]:
        raise ValueError("Financial intervention cohort changed")
    questions = [
        q for q in read(cohort) if q["family"] in {"correct-return", "wrong-return"}
    ]
    generated = {}
    for q in questions:
        begin = perf_counter_ns()
        echo, recomputed, steps = public_answers(q["prompt"])
        generated[q["id"]] = (echo, recomputed, steps, perf_counter_ns() - begin)
    # Only the grader below sees the condition, report identity or annotated target.
    sources = {s["id"]: s for s in pin["sources"]}
    rows = []
    counts = {}
    values = {}
    for q in questions:
        source = sources[q["source"]]
        target = Fraction(source["calculated"])
        tolerance = max(Fraction(source["tolerance"]), Fraction(1, 1000000))
        human = Fraction(
            scalar(re.sub(r"(?<=\d)\s+\.$", "", str(source["human_target"]).strip()))
        )
        echo, value, steps, ns = generated[q["id"]]
        decisions = [
            abs(v - target) <= tolerance
            or abs(v - human) <= Fraction(source["tolerance"])
            for v in (echo, value)
        ]
        condition = q["family"]
        count = counts.setdefault(condition, Counter())
        count.update(
            n=1,
            echo_correct=int(decisions[0]),
            recomputed_correct=int(decisions[1]),
            wall_ns=ns,
        )
        if value != values.setdefault(q["source"], value):
            raise ValueError("A changed return altered the arithmetic execution")
        rows.append(
            {
                "id": q["id"],
                "condition": condition,
                "echo": str(echo),
                "recomputed": str(value),
                "steps": steps,
                "echo_correct": decisions[0],
                "recomputed_correct": decisions[1],
                "wall_ns": ns,
            }
        )
    save(
        OUT / "finance-interventions/public-calculator.json",
        {
            "cohort": pin["sha256"],
            "source": digest(Path(__file__)),
            "reports": len(values),
            "summary": counts,
            "rows": rows,
            "scope": "Both readers receive the publisher's supplied program, evidence and public output-unit indicator. Echo reads the supplied return. Execution recomputes it from the operands. Timings omit selection and production of this privileged input.",
        },
    )
    print(counts)


if __name__ == "__main__":
    measure()
