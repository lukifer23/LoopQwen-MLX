"""Separate arithmetic execution, cell lookup, and retrieval on actual native program proposals."""

import argparse
from collections import Counter, defaultdict

from loopqwen.calculation_evidence import program_shape
from loopqwen.calculator_tool import execute
from loopqwen.generalist_calculator import decimal_answer
from loopqwen.io import digest, read, save
from scripts.generalist_calculator_data import PANEL
from scripts.generalist_calculator_results import ACTORS, FOLDER, correct, paired
from scripts.generalist_calculator_transfer import SPLIT, TRANSFER


def analyze(arm, transfer=False):
    split = SPLIT if transfer else "exhibits"
    path = TRANSFER if transfer else PANEL
    source = FOLDER / "agreement" / split / (arm + ".json")
    agreement = read(source)
    native_score = read(FOLDER / split / (arm + ".json"))
    if digest(path) != native_score["cohort"]:
        raise ValueError("Different exhibit worlds")
    groups = defaultdict(dict)
    rows = []
    shapes = defaultdict(Counter)
    for w in read(path)["worlds"]:
        unit = w["sampling_unit"] if transfer else w["company"]
        flags = defaultdict(list)
        for fork in w["forks"]:
            row = agreement["rows"][len(rows)]
            key = f"{w['id']}/{fork['edition']}/{fork['query']}"
            if (row["id"], row["unit"], row["gold"]) != (key, unit, fork["gold"]):
                raise ValueError("Different fork or target")
            plan = row["native_plan"]
            model = row["choices"]["native"]
            if plan:
                model = decimal_answer(execute(plan["steps"])[-1])
                if model != plan["value"]:
                    raise ValueError(
                        "Independent execution differs from proposed value"
                    )
            named = row["retrieval"]["method"] == "named-cell"
            calculated = fork["query"] == 0
            if named == calculated:
                raise ValueError("Unexpected lookup or arithmetic classification")
            choices = {
                "native": row["choices"]["native"],
                "execute": model,
                "execute_and_lookup": row["choices"]["retrieved"] if named else model,
                "ground_and_lookup": row["choices"]["retrieved"]
                if named
                else model
                if row["grounded"]
                else row["choices"]["native"],
                "prefer_any_plan": row["choices"]["retrieved"]
                if named or not plan
                else model,
                "retrieved": row["choices"]["retrieved"],
                "grounded": row["choices"]["grounded"],
            }
            outcome = {
                k: correct(v, fork["gold"], calculated) for k, v in choices.items()
            }
            detail = None
            if calculated:
                state = shapes["original" if not fork["edition"] else "amended"]
                state["requests"] += 1
                if plan:
                    native_args, native_ops = program_shape(plan["steps"])
                    teacher_args, teacher_ops = program_shape(fork["steps"])
                    detail = {
                        "same_numeric_multiset": native_args == teacher_args,
                        "same_operations_multiset": native_ops == teacher_ops,
                        "correct_execution": outcome["execute"],
                    }
                    state["proposed"] += 1
                    for k, hit in detail.items():
                        state[k] += hit
                    state["same_multisets_and_wrong"] += all(
                        (
                            detail["same_numeric_multiset"],
                            detail["same_operations_multiset"],
                            not outcome["execute"],
                        )
                    )
            for k, yes in outcome.items():
                flags[k].append(yes)
            rows.append(
                {
                    "id": key,
                    "unit": unit,
                    "edition": fork["edition"],
                    "query": fork["query"],
                    "gold": fork["gold"],
                    "program": plan["steps"] if plan else None,
                    "reference": fork["steps"],
                    "structure": detail,
                    "answers": choices,
                    "outcomes": outcome,
                }
            )
        for k, yes in flags.items():
            groups[k][unit] = all(yes)
    if (
        len(rows) != len(agreement["rows"])
        or groups["native"] != native_score["complete"]
        or sum(groups["grounded"].values()) != agreement["complete"]["grounded"]
    ):
        raise ValueError("Original native or joint result changed")
    comparisons = (
        ("execute", "native"),
        ("execute_and_lookup", "execute"),
        ("ground_and_lookup", "execute_and_lookup"),
        ("grounded", "execute_and_lookup"),
        ("grounded", "prefer_any_plan"),
        ("grounded", "retrieved"),
    )
    result = {
        "source": digest(source),
        "worlds": digest(path),
        "shapes": shapes,
        "complete": {k: sum(v.values()) for k, v in groups.items()},
        "effects": {
            a + "-vs-" + b: paired(groups[a], groups[b]) for a, b in comparisons
        },
        "rows": rows,
        "scope": "Fixed native replies under alternate execution and lookup policies. Teacher comparisons diagnose numeric and operator multisets, which ignore order and can miss algebraically equivalent programs. Teacher information enters only after delivery.",
    }
    save(FOLDER / "agreement/plan-effects" / split / (arm + ".json"), result)
    print(arm, result["complete"], dict(shapes))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ACTORS)
    p.add_argument("--transfer", action="store_true")
    analyze(**vars(p.parse_args()))
