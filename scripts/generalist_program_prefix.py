"""Test whether a previously executed calculator step already supported the answer."""

import ast
import re
import time
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

from loopqwen.calculator_tool import execute
from loopqwen.generalist_calculator import decimal_answer
from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import FOLDER, correct, paired
from scripts.generalist_material import DATA, ROOT
from scripts.generalist_modulation_fit import ARMS, DEST
from scripts.generalist_service_precision import ARM as QBASE
from scripts.generalist_service_scale_fit import PARENT

ADDITIVE = re.compile(
    r"\b(total|sum|combin(?:e|ed|ation)|chang(?:e|ed)|differ(?:ence|ed)|increase|decrease)\b",
    re.IGNORECASE,
)
QUALIFIED = re.compile(
    r"%|\b(percent(?:age)?s?|rates?|ratios?|thousands?|millions?|billions?|trillions?"
    r"|cents?|basis points?|times|per|averages?|fractions?|proportions?)\b",
    re.IGNORECASE,
)
POWER = {10**k for k in range(1, 10)}
ADDITIVE_NODES = (
    ast.BinOp,
    ast.UnaryOp,
    ast.UAdd,
    ast.USub,
    ast.Add,
    ast.Sub,
    ast.Name,
    ast.Load,
    ast.Constant,
)


def return_index(question, steps):
    """Read only the public question and expressions accepted by the calculator."""
    last = len(steps) - 1
    if last < 1 or not ADDITIVE.search(question) or QUALIFIED.search(question):
        return last
    end = ast.parse(steps[-1].strip(), mode="eval").body
    if not isinstance(end, ast.BinOp) or not isinstance(end.op, (ast.Mult, ast.Div)):
        return last
    ref, factor = end.left, end.right
    if isinstance(end.op, ast.Mult) and isinstance(ref, ast.Constant):
        ref, factor = factor, ref
    if not (
        isinstance(ref, ast.Name)
        and ref.id == f"r{last}"
        and isinstance(factor, ast.Constant)
        and factor.value in POWER
    ):
        return last
    binary = False
    for expression in steps[:-1]:
        for node in ast.walk(ast.parse(expression.strip(), mode="eval").body):
            if not isinstance(node, ADDITIVE_NODES):
                return last
            binary |= isinstance(node, ast.BinOp)
    return last - 1 if binary else last


def replay(row, question):
    action = row["delivery"]
    base = row["correct"]
    if action["status"] != "executed":
        return base, base, {"executed": 0}
    values = execute(action["steps"])
    if list(map(str, values)) != action["values"]:
        raise ValueError("Independent execution changed a stored intermediate")
    affected = row["id"].rsplit("/", 1)[-1] == "0"
    hit = partial(correct, target=row["gold"], edited=affected)
    if decimal_answer(values[-1]) != action["answer"] or hit(action["answer"]) != base:
        raise ValueError("Final-action score differs")
    start = time.perf_counter_ns()
    i = return_index(question, action["steps"])
    answer = action["answer"] if i == len(values) - 1 else decimal_answer(values[i])
    elapsed = time.perf_counter_ns() - start
    # Only the ceiling can select an intermediate by its correctness.
    correct_steps = [j for j, v in enumerate(values) if hit(decimal_answer(v))]
    info = {
        "executed": 1,
        "steps": len(values),
        "selected_step": i + 1,
        "correct_steps": [j + 1 for j in correct_steps],
        "cpu_ns": elapsed,
    }
    if i != len(values) - 1 or (correct_steps and not base):
        info.update(
            question=question,
            program=action["steps"],
            values=action["values"],
            final_value=action["answer"],
            selected=answer,
            gold=row["gold"],
        )
    return hit(answer), bool(correct_steps), info


def evaluate(arm):
    files, panels, records = {}, {}, {}
    for split, category, field in (
        ("calculator-exhibits", "exhibits", "company"),
        ("calculator-tatqa", "calculator-tatqa", "sampling_unit"),
    ):
        public = DATA / (split + ".json")
        path = FOLDER / category / (arm + ".json")
        measured = read(path)
        for p in (public, path):
            files[str(p)] = digest(p)
        if (
            files[str(public)]
            != read(next(iter(measured["raw"])))["identity"]["cohort"]
        ):
            raise ValueError("Different public questions")
        questions = read(public)
        groups = defaultdict(dict)
        for r, q in zip(measured["rows"], questions, strict=True):
            if r["id"] != q["id"] or r["id"] in records:
                raise ValueError("Unmatched or repeated request")
            question = q["prompt"].rsplit("\n\n", 1)[-1]
            selected, oracle, info = replay(r, question)
            _, ed, fork = r["id"].rsplit("/", 2)
            key = (int(ed), int(fork))
            group = groups[r[field]]
            if key in group:
                raise ValueError("Repeated fork")
            group[key] = r["id"]
            records[r["id"]] = dict(
                final=r["correct"], rule=selected, oracle=oracle, **info
            )
        for source, g in groups.items():
            if set(g) != {(0, 0), (1, 0), (0, 1), (1, 1)}:
                raise ValueError("Incomplete financial source")
            if (
                all(records[k]["final"] for k in g.values())
                != measured["complete"][source]
            ):
                raise ValueError("Different complete-source score")
        panels[category] = {
            category + "/" + s: list(g.values()) for s, g in groups.items()
        }
    both = {s: r for gs in panels.values() for s, r in gs.items()}
    if len(both) != 116 or len(records) != 464:
        raise ValueError("Incomplete cross-publisher comparison")
    tables = {}
    for panel, sources in [*panels.items(), ("all", both)]:
        requests = [k for block in sources.values() for k in block]
        scores = {
            m: {s: all(records[k][m] for k in ids) for s, ids in sources.items()}
            for m in ("final", "rule", "oracle")
        }
        counts = Counter()
        for key in requests:
            r = records[key]
            counts.update(
                requests=1,
                executed=r["executed"],
                final=r["final"],
                rule=r["rule"],
                oracle=r["oracle"],
                rule_rescues=r["rule"] and not r["final"],
                rule_spoils=r["final"] and not r["rule"],
                rule_unchanged_wrong=not (r["rule"] or r["final"]),
                emitted_intermediate_correct_after_wrong_final=r["oracle"]
                and not r["final"],
                rule_changed_step=r.get("selected_step") != r.get("steps"),
                rule_cpu_nanoseconds=r.get("cpu_ns", 0),
            )
        tables[panel] = {
            "requests": counts,
            "sources": {m: sum(flags.values()) for m, flags in scores.items()},
            "rule_vs_final": paired(scores["rule"], scores["final"]),
            "oracle_vs_final": paired(scores["oracle"], scores["final"]),
            "changed_sources": {
                s: {m: v[s] for m, v in scores.items()}
                for s in sources
                if len({v[s] for v in scores.values()}) > 1
            },
        }
    return {
        "inputs": files,
        "panels": tables,
        "interventions": {k: v for k, v in records.items() if "program" in v},
    }


def report():
    arms = [
        "base",
        QBASE,
        PARENT,
        *(a for a in ARMS if (DEST / (a + ".json")).exists()),
    ]
    results = {a: evaluate(a) for a in arms}
    save(
        DEST / "program-prefix.json",
        {
            "design": digest(ROOT / "program-prefix.md"),
            "implementation": digest(Path(__file__)),
            "arms": results,
            "scope": "Paired CPU replay on open data. The public rule and oracle reuse the original decode and executed calculator values. Timing covers only return selection and formatting on valid actions. The MAA example informed the rule. Bootstrap intervals resample sources, conditioned on these training orders.",
        },
    )
    for a, value in results.items():
        print(a, value["panels"]["all"]["sources"])


if __name__ == "__main__":
    report()
