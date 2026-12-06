"""Trace reference-prefix operand selection into free equation and action delivery."""

from collections import Counter
from fractions import Fraction

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import FOLDER as EXHIBITS
from scripts.generalist_decision_programs import audit_service, expression
from scripts.generalist_material import DATA, EXT, OUT, lines
from scripts.generalist_operand_campaign import LONG, PARENT
from scripts.generalist_operand_data import ARMS, FOLDER, SEEDS, TRAIN
from scripts.generalist_operand_probe import PROBE, PUBLIC, READERS
from scripts.generalist_operand_results import flags
from scripts.generalist_school_programs import linked, public_values


def composition(tree):
    if tree[0] == "number":
        return Counter([tree[1]]), Counter()
    leaves, operators = Counter(), Counter([tree[0]])
    for child in tree[1:]:
        a, b = composition(child)
        leaves.update(a)
        operators.update(b)
    return leaves, operators


def financial_disagreements():
    result = {}
    for seed in SEEDS:
        aligned, hard = [
            f"operand-{mode}-{seed}-1536-q8" for mode in ("aligned", "hard")
        ]
        for family, unit in (
            ("exhibits", "company"),
            ("calculator-tatqa", "sampling_unit"),
        ):
            a, b = [
                read(EXHIBITS / family / (arm + ".json")) for arm in (aligned, hard)
            ]
            if (
                a["complete"].keys() != b["complete"].keys()
                or a["cohort"] != b["cohort"]
            ):
                raise ValueError(family)
            pairs = {}
            for label, win in (("rescue", True), ("spoil", False)):
                groups = sorted(
                    k
                    for k, v in a["complete"].items()
                    if v == win and b["complete"][k] != v
                )
                item = {"groups": groups}
                if groups:
                    group = groups[0]
                    left, right = [
                        [r for r in side["rows"] if r[unit] == group] for side in (a, b)
                    ]
                    if len(left) != 4 or any(
                        x["id"] != y["id"] or x["gold"] != y["gold"]
                        for x, y in zip(left, right, strict=True)
                    ):
                        raise ValueError(group)
                    item["first_lexicographic_example"] = [
                        {
                            "id": x["id"],
                            "gold": x["gold"],
                            "aligned": x["delivery"],
                            "hard": y["delivery"],
                            "aligned_correct": x["correct"],
                            "hard_correct": y["correct"],
                        }
                        for x, y in zip(left, right, strict=True)
                    ]
                pairs[label] = item
            result[f"{seed}/{family}"] = pairs
    return result


def ordinary_equations(readers):
    dev = {r["source"]: r for r in read(PUBLIC)}
    source = {
        r["question"]: r["answer"] for r in lines(EXT / "gsm-test-official.jsonl")
    }
    prompts = {
        r["id"]: r["prompt"]
        for r in read(DATA / "development.json")
        if r["family"] == "grade-school-math"
    }
    reference = {k: linked(prompts[k], source[prompts[k]])["steps"] for k in dev}
    arms = {}
    for arm in readers:
        root = OUT / "generation/development" / LONG / "batch-8" / arm
        raw = {
            r["id"]: r
            for p in root.glob("*.json")
            for r in read(p)["rows"]
            if r["id"] in prompts
        }
        if raw.keys() != prompts.keys():
            raise ValueError(arm)
        scores = flags(arm, LONG)
        totals, accepted, records = Counter(), Counter(), []
        for k, r in sorted(raw.items()):
            d = r["action"]
            counts = {
                "sources": 1,
                d["status"]: 1,
                "delivered_correct": int(scores[k]["exact"]),
                "capped": int(r["capped"]),
            }
            row = {
                "id": k,
                "reference_steps": reference.get(k),
                "answer": d,
                "correct": scores[k]["exact"],
                "capped": r["capped"],
            }
            if d["status"] == "executed":
                proposed = expression(d["steps"])
                literals, ops = composition(proposed)
                values = public_values(prompts[k])
                counts["only_public_values"] = int(
                    all(Fraction(v) in values for v in literals)
                )
                if k in reference:
                    expected = expression(reference[k])
                    a, b = composition(expected)
                    counts.update(
                        same_expanded_expression=int(expected == proposed),
                        same_literal_multiset=int(a == literals),
                        same_operator_multiset=int(b == ops),
                    )
            row["counts"] = counts
            records.append(row)
            totals.update(counts)
            if k in reference:
                accepted.update(counts)
        arms[arm] = {
            "ordinary_school": totals,
            "reference_subset": accepted,
            "rows": records,
        }

    return arms


def diagnostic():
    dev = {r["source"]: r for r in read(PUBLIC)}
    arms = ordinary_equations(("base", PARENT, *ARMS))
    rows = {
        "training": [r for r in read(TRAIN) if r.get("uses")],
        "development": list(dev.values()),
    }
    shortcuts = {}
    for split, rr in rows.items():
        uses = [u for r in rr for u in r["uses"]]
        shortcuts[split] = {
            "locations": len(uses),
            "first_mention": sum(u["positive"][0] for u in uses),
            "last_mention": sum(u["positive"][-1] for u in uses),
            "expected_uniform_hits": sum(
                sum(u["positive"]) / len(u["positive"]) for u in uses
            ),
        }
    probes = {}
    for arm in READERS:
        rs = [r for p in sorted((PROBE / arm).glob("*.json")) for r in read(p)["rows"]]
        for split, rr in rows.items():
            seen = [r for r in rs if r["split"] == split]
            sources = {r["source"] for r in seen}
            if len(seen) != len(sources) or not sources.issubset(
                {v["source"] for v in rr}
            ):
                raise ValueError(arm)
            probes[arm, split] = {r["source"]: r for r in seen}
    changes = {}
    for aligned in (a for a in ARMS if "-aligned-" in a):
        hard = aligned.replace("-aligned-", "-hard-")
        for split, population in rows.items():
            a, b = probes[aligned, split], probes[hard, split]
            keys = sorted(a.keys() & b.keys())
            if not keys:
                continue
            gains = np.array(
                [
                    a[k]["correct"] / a[k]["n"] - b[k]["correct"] / b[k]["n"]
                    for k in keys
                ]
            )
            draws = (
                np.random.default_rng(62213).choice(gains, (20000, len(keys))).mean(1)
            )
            changes[aligned + "/" + split] = {
                "paired_sources": len(keys),
                "planned_sources": len(population),
                "source_average_gain": float(gains.mean()),
                "paired_interval": np.quantile(draws, [0.025, 0.975]).tolist(),
            }
    save(
        FOLDER / "error-analysis.json",
        {
            "references": digest(PUBLIC),
            "arms": arms,
            "location_shortcuts": shortcuts,
            "paired_probes": changes,
            "financial_disagreements": financial_disagreements(),
            "financial_programs": {
                arm: audit_service(arm) for arm in ("base", PARENT, *ARMS)
            },
            "scope": "Probes condition on the reference calculation prefix. Free equation analysis scores only actual executable proposals. Expanded trees commute addition and multiplication. Matching numerical leaves cannot identify which of two equal-valued source mentions was used. Unlabelled questions remain in the 32-source release metric.",
        },
    )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scale", action="store_true")
    if cli.parse_args().scale:
        from scripts.generalist_service_scale_fit import (
            ARMS as scaled,
        )
        from scripts.generalist_service_scale_fit import (
            FOLDER as folder,
        )
        from scripts.generalist_service_scale_fit import (
            PARENT as parent,
        )

        readers = [
            "base",
            parent,
            *(a for a in scaled if (folder / (a + ".json")).exists()),
        ]
        results = ordinary_equations(readers)
        save(
            folder / "school-actions.json",
            {
                "reference_subset": digest(PUBLIC),
                "arms": results,
                "scope": "All 32 ordinary school questions and all 14 linked reference programs. Expanded canonical trees commute addition and multiplication. Equally valued literals cannot identify a specific mention. Algebraically distinct correct programs still receive final-answer credit.",
            },
        )
        for a, v in results.items():
            print(a, dict(v["reference_subset"]))
    else:
        diagnostic()
