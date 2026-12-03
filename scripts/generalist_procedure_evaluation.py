"""Replay fresh edited rulebooks and measure transfer into broad language service."""

import argparse
import re
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.generate import batch_generate

from loopqwen.generalist import load_native
from loopqwen.io import digest, read, save
from loopqwen.procedure_depth import install_adapter
from scripts.generalist_campaign import commands
from scripts.generalist_evaluate import PROCEDURE_TRANSFER, load_arm
from scripts.generalist_fit import BUDGET
from scripts.generalist_material import OUT
from scripts.generalist_procedure_transfer import (
    COHORT,
    DESIGN,
    FOLDER,
    PARENT,
    SPECIALIST,
    TRANSFER,
)
from scripts.middle_depth_budget import worker

ARMS = ("base", "rule-specialist", PARENT + "-q8", TRANSFER + "-q8")


def run_rules(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    pin = read(COHORT)
    if pin["design"] != digest(DESIGN) or len(pin["worlds"]) != 192:
        raise ValueError("Unregistered worlds")
    with worker(
        "eval",
        "generalist-procedure-transfer-rules-" + arm,
        root=OUT,
        budgets=BUDGET,
        group_budget=PROCEDURE_TRANSFER,
    ) as guard:
        start = time.monotonic()
        if arm == "rule-specialist":
            model, tok = load_native(candidate=False)
            install_adapter(model)
            if digest(SPECIALIST) != read(SPECIALIST.with_suffix(".json"))["sha256"]:
                raise ValueError("Specialist weights differ")
            model.load_weights(str(SPECIALIST), strict=False)
            model.eval()
            mx.eval(model.parameters())
            identity = digest(SPECIALIST)
        else:
            model, tok, identity, _, _ = load_arm(arm)
        loaded = time.monotonic() - start
        eos = tok.eos_token_id
        tok.eos_token_ids = [eos]
        ident = {
            "weights": identity,
            "cohort": digest(COHORT),
            "design": digest(DESIGN),
            "eos": eos,
            "bits": 8 if arm.endswith("-q8") else 16,
            "decoder_cap": 6,
        }
        worlds = pin["worlds"]
        for first in range(0, len(worlds), 8):
            dest = FOLDER / "rules" / arm / f"{first:04}.json"
            group = worlds[first : first + 8]
            if dest.exists():
                b = read(dest)
                if b["identity"] != ident or [r["world"] for r in b["rows"][::4]] != [
                    w["id"] for w in group
                ]:
                    raise ValueError("Completed rule batch changed")
                continue
            guard()
            requests = [(w, e, q) for w in group for e in (0, 1) for q in (0, 1)]
            start = time.monotonic()
            ids = [
                tok.encode(w["documents"][e]) + tok.encode(w["questions"][q])
                for w, e, q in requests
            ]
            replies = batch_generate(
                model,
                tok,
                ids,
                max_tokens=6,
                return_token_ids=True,
                prefill_batch_size=4,
                completion_batch_size=8,
                prefill_step_size=192,
            )
            mx.synchronize()
            seconds = time.monotonic() - start
            rows = []
            for (w, e, q), tokens in zip(requests, replies.token_ids, strict=True):
                delivered = tok.decode(tokens)
                for j in range(1, len(tokens) + 1):
                    prefix = tok.decode(tokens[:j])
                    if "\n" in prefix:
                        delivered = prefix
                        break
                pick = delivered.strip()
                gold = w["answers"][e][q]
                rows.append(
                    {
                        "world": w["id"],
                        "depth": w["depth"],
                        "edition": e,
                        "query": q,
                        "ids": tokens,
                        "full_text": tok.decode(tokens),
                        "delivered": delivered,
                        "gold": gold,
                        "changed": w["answers"][0][q] != w["answers"][1][q],
                        "malformed": pick not in {"A", "B", "C"},
                        "correct": pick == gold,
                    }
                )
            save(
                dest,
                {
                    "identity": ident,
                    "load_seconds": loaded,
                    "batch_seconds": seconds,
                    "rows": rows,
                },
            )
            print(arm, first + len(group), round(seconds, 3), flush=True)


def first_station():
    worlds = read(COHORT)["worlds"]
    keys = [(w["id"], e, q) for w in worlds for e in (0, 1) for q in (0, 1)]
    checks = {}
    examples = {}
    eligible = {}
    for arm in ARMS:
        files = sorted((FOLDER / "rules" / arm).glob("*.json"))
        rows = [r for p in files for r in read(p)["rows"]]
        if [(r["world"], r["edition"], r["query"]) for r in rows] != keys:
            raise ValueError("Incomplete source-paired prefixes")
        first = [re.match(r"\s*([ABC])\b", r["full_text"]) for r in rows]
        correct = np.array(
            [bool(m and m[1] == r["gold"]) for r, m in zip(rows, first, strict=True)]
        ).reshape(-1, 4)
        strict = np.array([r["correct"] for r in rows]).reshape(-1, 4)
        if np.any(strict & ~correct):
            raise ValueError("Relaxed prefix rule removed a valid station")
        checks[arm] = {
            "strict_answers": int(strict.sum()),
            "first_letters_matching": int(correct.sum()),
            "strict_groups": int(strict.all(axis=1).sum()),
            "first_letter_groups": int(correct.all(axis=1).sum()),
            "inputs": {p.name: digest(p) for p in files},
        }
        eligible[arm] = correct.all(axis=1)
        examples[arm] = [
            {
                "world": r["world"],
                "gold": r["gold"],
                "full_text": r["full_text"],
                "delivered": r["delivered"],
            }
            for r in rows[:4]
        ]
    parent, child = (eligible[k + "-q8"] for k in (PARENT, TRANSFER))
    save(
        FOLDER / "first-station.json",
        {
            "cohort": digest(COHORT),
            "arms": checks,
            "rescued_first_letter_groups": int(np.sum(~parent & child)),
            "spoiled_first_letter_groups": int(np.sum(parent & ~child)),
            "first_public_world": worlds[0],
            "first_fork_outputs": examples,
            "scope": "Post-hoc prefix sensitivity. A matching first letter in a copied rule can be accidental. The release endpoint requires a complete delivered station.",
        },
    )
    print(
        {k: (v["strict_groups"], v["first_letter_groups"]) for k, v in checks.items()}
    )


def report():
    records = {}
    worlds = read(COHORT)["worlds"]
    order = [w["id"] for w in worlds]
    costs = {}
    for arm in ARMS:
        files = sorted((FOLDER / "rules" / arm).glob("*.json"))
        rows = [r for file in files for r in read(file)["rows"]]
        if [(r["world"], r["edition"], r["query"]) for r in rows] != [
            (i, e, q) for i in order for e in (0, 1) for q in (0, 1)
        ]:
            raise ValueError("Missing or misordered source")
        correct = np.array([r["correct"] for r in rows]).reshape(-1, 4)
        records[arm] = np.all(correct, axis=1)
        costs[arm] = {
            "complete": int(records[arm].sum()),
            "individual": int(correct.sum()),
            "groups": len(worlds),
            "requests": len(rows),
            "malformed": sum(r["malformed"] for r in rows),
            "service_seconds": sum(read(p)["batch_seconds"] for p in files),
            "complete_by_depth": [int(records[arm][k::3].sum()) for k in range(3)],
            "edited_request_answers": sum(r["correct"] for r in rows if r["changed"]),
            "stable_request_answers": sum(
                r["correct"] for r in rows if not r["changed"]
            ),
            "batches": {p.name: digest(p) for p in files},
        }
    tname = TRANSFER + "-q8"
    differences = records[tname].astype(int) - records[PARENT + "-q8"].astype(int)
    rng = np.random.default_rng(68413)
    draws = np.mean(
        [rng.choice(differences[k::3], (12000, 64)).mean(axis=1) for k in range(3)],
        axis=0,
    )
    lo, hi = np.quantile(draws, [0.025, 0.975])
    p = OUT / "comparison/development/thinking" / (tname + "-vs-" + PARENT + "-q8.json")
    ordinary = read(p)
    intervals = {k: ordinary[k]["interval"] for k in ("primary", "screen")}
    success = (
        differences.mean() >= 0.05
        and lo > 0
        and all(ci[0] > -0.03 for ci in intervals.values())
    )
    save(
        FOLDER / "result.json",
        {
            "cohort": digest(COHORT),
            "arms": costs,
            "procedure_gain": float(differences.mean()),
            "rescues": int(np.sum(differences > 0)),
            "spoils": int(np.sum(differences < 0)),
            "world_paired_95pct": [lo, hi],
            "ordinary_comparison": digest(p),
            "ordinary_intervals": intervals,
            "qualifies_for_replication": bool(success),
        },
    )
    print([(arm, costs[arm]["complete"]) for arm in ARMS], success)


def campaign():
    run, grade = commands(
        Path("outputs/generalist-procedure-transfer"), FOLDER / "commands.json"
    )
    # One set of weights for the original seven domains and all edited-procedure requests.
    for arm in ARMS:
        run("procedure_evaluation", "rules", "--arm", arm)
    name = TRANSFER + "-q8"
    grade(name)
    for control in ("base", PARENT + "-q8"):
        run("compare", name, "development", "--control", control)
    run("retention", name)
    run("retention_effects", name, "base")
    report()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("rules", "report", "first-station", "campaign"))
    p.add_argument("--arm", choices=ARMS)
    a = p.parse_args()
    if a.action == "rules":
        run_rules(a.arm)
    elif a.action == "first-station":
        first_station()
    elif a.action == "report":
        report()
    else:
        campaign()
