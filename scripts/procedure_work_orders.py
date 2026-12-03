"""Evaluate the complete purchasing decision including rationale, operative clause and another store."""

import argparse
import json
import random
import re
import sqlite3
from loopqwen.io import save, read
from loopqwen.procedure_cli import policy
from scripts.procedure_attempts import ROOT, OUT, BUDGET
from scripts.procedure_panel import Reader
from scripts.middle_depth_budget import worker


def cases():
    worlds = []
    for i in range(16):
        rng = random.Random(f"workorder-final/{i}")
        names = rng.sample(
            ["Grove", "Iris", "Sable", "Reed", "Flint", "West", "Ilex", "North"], 2
        )
        high = rng.randrange(170, 243) * 100
        costs = [
            rng.randrange(120, 190) * 10,
            rng.randrange(60, 130) * 10,
            rng.randrange(15, 45) * 10,
        ]
        charge = rng.randrange(3, 9) * 100
        offer = high - sum(costs) - charge // 2
        stable_offer = offer if i % 2 else high
        group = []
        for e in (0, 1):
            applies = e == (i // 2) % 2
            duplicate = i % 4 == 3
            clause = "transport" if applies else "inspection"
            lines = []
            facts = {}
            for q, n in enumerate(names):
                amounts = [
                    (high, "expects", "proceeds"),
                    (costs[0], "requires", "contribution"),
                    (costs[1], "deducts", "recon"),
                    (costs[2], "deducts", "fees"),
                ]
                if q == 0 and (applies or duplicate):
                    amounts.append((charge, "deducts", clause))
                labels = []
                for k, (amount, verb, role) in enumerate(amounts):
                    key = n + "-" + role
                    labels.append(key)
                    unit = "cents" if (i + k) % 2 else "dollars"
                    lines.append(
                        f"[{key}] Store {n} {verb} {amount * (100 if unit == 'cents' else 1):,} {unit} {'in' if k == 0 else 'for'} {role}."
                    )
                facts[n] = labels
            rng.shuffle(lines)
            doc = "\n".join(lines)
            for q, (name, bid) in enumerate(zip(names, (offer, stable_offer))):
                query = f"Store {name}, offer {bid:,} dollars"
                gold = policy(doc, query)
                with sqlite3.connect(":memory:") as db:
                    cap = db.execute(
                        "SELECT ?-?-?-?-?",
                        (
                            high,
                            *costs,
                            charge if q == 0 and (applies or duplicate) else 0,
                        ),
                    ).fetchone()[0]
                if cap * 100 != gold["cap_cents"] or set(facts[name]) != set(
                    gold["clauses"]
                ):
                    raise ValueError(query)
                question = (
                    query
                    + ". Give one JSON object with cap in whole dollars, decision accept or decline, "
                    "all supporting clause IDs, and a brief rationale. Use keys cap, decision, clauses, rationale."
                )
                group.append(
                    dict(
                        edition=e,
                        q=q,
                        doc=doc,
                        question=question,
                        gold=gold,
                        same_number_different_clause=duplicate and q == 0,
                    )
                )
        worlds.append(dict(id=i, rows=group))
    save(ROOT / "policy-jobs.json", worlds)


def grade(raw, gold):
    try:
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
        obj = json.loads(text)
        if not isinstance(obj, dict):
            raise ValueError("not an object")
    except (ValueError, TypeError):
        return dict(
            malformed=True,
            cap=False,
            action=False,
            clauses=False,
            rationale=False,
            complete=False,
        )
    cap = str(obj.get("cap", "")).replace(",", "") == str(gold["cap_cents"] // 100)
    action = str(obj.get("decision", "")).strip().lower() == gold["action"]
    cited = obj.get("clauses")
    clauses = (
        isinstance(cited, list)
        and all(isinstance(s, str) for s in cited)
        and set(cited) == set(gold["clauses"])
    )
    reason = str(obj.get("rationale", "")).lower().replace(",", "")
    # A reproducible partial rationale check: both decision amounts and a comparison.
    rationale = (
        str(gold["cap_cents"] // 100) in reason
        and str(gold["offer_cents"] // 100) in reason
        and bool(
            re.search(
                r"above|below|exceed|greater|less|within|over|under|equal|higher|lower|[<>]",
                reason,
            )
        )
    )
    return dict(
        malformed=False,
        cap=cap,
        action=action,
        clauses=clauses,
        rationale=rationale,
        complete=bool(cap and action and clauses and rationale),
    )


def evaluate(arm):
    with worker("procedure", "work-orders-" + arm, root=OUT, budgets=BUDGET) as guard:
        reader = Reader(arm)
        rows = []
        for w in read(ROOT / "policy-jobs.json")[:4]:
            for r in w["rows"]:
                p = reader.decode(
                    r["doc"] + "\n" + r["question"], "instruct", 160, guard
                )
                rows.append(
                    dict(
                        world=w["id"],
                        edition=r["edition"],
                        query=r["q"],
                        **p,
                        **grade(p["delivered"], r["gold"]),
                    )
                )
        save(
            OUT / "policy-jobs" / (arm + ".json"),
            dict(identity=reader.identity, rows=rows),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("cohort", "evaluate"))
    p.add_argument("--arm", default="base")
    a = p.parse_args()
    cases() if a.action == "cohort" else evaluate(a.arm)
