"""Trace the original and amended amounts in calculations delivered on complete filings."""

from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from loopqwen.calculation_evidence import program_shape
from loopqwen.io import digest, read, save
from scripts.generalist_calculator_data import PANEL
from scripts.generalist_calculator_results import correct
from scripts.generalist_filing_campaign import ARMS, CONTEXT, FOLDER, PARENT


def measure(arm):
    path = CONTEXT / (arm + ".json")
    result = read(path)
    answers = {row["id"]: row for row in result["answers"]}
    worlds = read(PANEL)["worlds"]
    if len(answers) != 288 or len(worlds) != 64:
        raise ValueError("Incomplete context panel")
    counts = defaultdict(Counter)
    examples = {}
    for world in worlds:
        flags = []
        details = []
        old = str(Fraction(world["edit"]["before"]))
        new = str(Fraction(world["edit"]["after"]))
        for fork in world["forks"]:
            edition, query = fork["edition"], fork["query"]
            key = f"{world['id']}/{edition}/{query}"
            row = answers[key]
            action = row["action"]
            hit = not row["capped"] and correct(
                action["answer"], fork["gold"], query == 0
            )
            if hit != row["correct"] or row["group"] != world["company"]:
                raise ValueError(key)
            flags.append(hit)
            if query:
                continue
            bucket = counts["amended" if edition else "original"]
            bucket["questions"] += 1
            bucket["correct"] += hit
            bucket["unfinished"] += row["capped"]
            detail = {"id": key, "correct": hit, "outcome": action["status"]}
            if action["status"] == "executed":
                operands, operators = program_shape(action["steps"])
                expected, expected_ops = program_shape(fork["steps"])
                bucket["executed"] += 1
                traits = {
                    "matched_operands": operands == expected,
                    "matched_operations": operators == expected_ops,
                    "both_matched": operands == expected and operators == expected_ops,
                }
                if edition:
                    eligible = old not in expected and new in expected
                    traits["reference_uses_new_exclusively"] = eligible
                    traits["used_old_omitted_new"] = (
                        eligible and old in operands and new not in operands
                    )
                    traits["used_new_omitted_old"] = (
                        eligible and new in operands and old not in operands
                    )
                bucket.update(traits)
                detail.update(traits)
            details.append(detail)
        if all(flags) != result["complete"][world["company"]]:
            raise ValueError(world["id"])
        examples[world["company"]] = details
    return {"source": digest(path), "counts": counts, "companies": examples}


def main():
    save(
        FOLDER / "amendment-operands.json",
        {
            "worlds": digest(PANEL),
            "program_shape": digest(Path("loopqwen/calculation_evidence.py")),
            "scope": "Open diagnostic on executed structured actions. Equivalent arithmetic may have different multisets. Old-only and new-only flags require the reference to include the amended amount and exclude the old amount.",
            "arms": {arm: measure(arm) for arm in ("base", PARENT, *ARMS)},
        },
    )


if __name__ == "__main__":
    main()
