"""Estimate mixture effects across both optimizer orders while resampling sources once."""

from collections import defaultdict

import numpy as np

from loopqwen.io import read, save
from scripts.generalist_anchor_workload import workload
from scripts.generalist_calculator_results import FOLDER as CALCULATOR
from scripts.generalist_filing_campaign import CONTEXT
from scripts.generalist_filing_edits import measure as amended_operands
from scripts.generalist_material import OUT
from scripts.generalist_technical_results import FOLDER, PAIRS, PARENT


def source_interval(values):
    values = np.asarray(values, dtype=float)
    draws = (
        np.random.default_rng(59117).choice(values, (20000, len(values))).mean(axis=1)
    )
    return {
        "sources": len(values),
        "mean": float(values.mean()),
        "interval": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def outcomes(arm):
    result, _ = workload(arm)
    result["expanded"] = read(CONTEXT / (arm + ".json"))["complete"]
    return result


def main():
    action_diffs = defaultdict(list)
    nll_diffs = defaultdict(list)
    for book, mixed in PAIRS:
        a, b = outcomes(book), outcomes(mixed)
        for family, old in a.items():
            new = b[family]
            if old.keys() != new.keys():
                raise ValueError(family)
            action_diffs[family].append(
                {k: int(new[k]) - int(v) for k, v in old.items()}
            )
        old_rows, new_rows = [
            {
                r["id"]: r
                for r in read(OUT / "retention" / (arm + ".json"))["rows"]
                if r["family"] in ("books", "documentation")
            }
            for arm in (book, mixed)
        ]
        if old_rows.keys() != new_rows.keys():
            raise ValueError("Different retention enrollment")
        values = defaultdict(lambda: defaultdict(list))
        for key, old in old_rows.items():
            new = new_rows[key]
            if (old["group"], old["tokens"]) != (new["group"], new["tokens"]) or old[
                "tokens"
            ] != [64]:
                raise ValueError(key)
            values[old["family"]][old["group"]].append(
                (old["ll"][0] - new["ll"][0]) / 64
            )
        for family, groups in values.items():
            if any(len(v) != 4 for v in groups.values()):
                raise ValueError(family)
            nll_diffs[family].append({k: float(np.mean(v)) for k, v in groups.items()})
    pooled = {}
    examples = {}
    for family, (first, second) in (action_diffs | nll_diffs).items():
        if first.keys() != second.keys():
            raise ValueError("Training orders evaluated different sources")
        pooled[family] = source_interval(
            [(v + second[k]) / 2 for k, v in first.items()]
        )
        if family in action_diffs:
            pooled[family]["rescued_both_orders"] = sum(
                first[k] == second[k] == 1 for k in first
            )
            pooled[family]["spoiled_both_orders"] = sum(
                first[k] == second[k] == -1 for k in first
            )
            pooled[family]["opposite_changes"] = sum(
                first[k] * second[k] == -1 for k in first
            )
    # Choose at most one example per direction and publisher, before examining model answers.
    for corpus in ("exhibits", "calculator-tatqa"):
        results = {
            a: read(CALCULATOR / corpus / (a + ".json")) for pair in PAIRS for a in pair
        }
        first, second = action_diffs[corpus]
        for direction, delta in (("rescue", 1), ("spoil", -1)):
            candidates = sorted(k for k in first if first[k] == second[k] == delta)
            if not candidates:
                continue
            selected = candidates[0]
            example = {}
            for arm, r in results.items():
                unit = "company" if corpus == "exhibits" else "sampling_unit"
                rows = [v for v in r["rows"] if v[unit] == selected]
                if len(rows) != 4:
                    raise ValueError(selected)
                example[arm] = [
                    {k: v[k] for k in ("id", "gold", "delivery", "correct")}
                    for v in rows
                ]
            examples[corpus + "/" + direction] = {"source": selected, "arms": example}
    expanded = {arm: read(CONTEXT / (arm + ".json")) for pair in PAIRS for arm in pair}
    first, second = action_diffs["expanded"]
    for unit in sorted(first):
        if not first[unit] or not second[unit]:
            continue
        examples["expanded/" + unit] = {
            "source": unit,
            "changes": [first[unit], second[unit]],
            "arms": {
                arm: [
                    row
                    for row in result["answers"]
                    if row["group"] == unit and row["family"] != "ordinary-table"
                ]
                for arm, result in expanded.items()
            },
        }
    save(
        FOLDER / "pooled.json",
        {
            "pairs": PAIRS,
            "expanded_operand_counts": {
                a: amended_operands(a)["counts"]
                for a in [PARENT, *(a for pair in PAIRS for a in pair)]
            },
            "effects": pooled,
            "examples": examples,
            "scope": "Mean of the two order-specific differences per independent source. Percent-correct fractions for service, NLL nats/token for retention. Source bootstrap conditions on the two trained orders. Does not estimate variation over additional fits.",
        },
    )


if __name__ == "__main__":
    main()
