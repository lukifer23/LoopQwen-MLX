"""Intervene on the computed deadline while keeping the procedure and receipt fixed."""

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from loopqwen.calendar_policy import answer, compile_schedule, hh, minute
from loopqwen.generalist_calculator import deliver
from loopqwen.generate_cli import render
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_calendar_handoff import PUBLIC as ORIGINAL
from scripts.generalist_calendar_handoff import WORLDS
from scripts.generalist_campaign import commands
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_service_scale_fit import ARMS, EVAL, FOLDER

SPLIT = "clearance-return"
PIN = ROOT / (SPLIT + ".json")
DESIGN = PIN.with_suffix(".md")
PUBLIC = DATA / (SPLIT + ".json")
DEST = FOLDER / SPLIT
READERS = ("base", *ARMS)
CONDITIONS = ("unaided", "verified", "donor")
LIMIT = ("scale-clearance-return", 360)


def build():
    tok = AutoTokenizer.from_pretrained(local_snapshot(), local_files_only=True)
    originals = {r["id"]: r["prompt_ids"] for r in read(ORIGINAL)}
    strata = defaultdict(list)
    compiled = {}
    for w in read(WORLDS):
        states = [compile_schedule(e["document"]) for e in w["editions"]]
        gold = [e["gold"][1] for e in w["editions"]]
        strata[tuple(gold)].append(w)
        compiled[w["id"]] = states
    if len(strata) != 4 or {len(v) for v in strata.values()} != {8}:
        raise ValueError("Unbalanced policy edits")
    rng = random.Random(308527)
    requests, labels = [], []
    for i in range(8):
        block = [ws[i] for _, ws in sorted(strata.items())]
        rng.shuffle(block)
        for w in block:
            states = compiled[w["id"]]
            for edition, e in enumerate(w["editions"]):
                question = e["questions"][1]
                truth = answer(states[edition], question)
                other = answer(states[1 - edition], question)
                if [truth, other] != [
                    e["gold"][1],
                    w["editions"][1 - edition]["gold"][1],
                ]:
                    raise ValueError("Rendered decision failed execution")
                rs = []
                for cond in CONDITIONS:
                    note = ""
                    returned = None
                    if cond != "unaided":
                        state = states[edition if cond == "verified" else 1 - edition]
                        returned = hh(state["cutoffs"][w["target"]])
                        trusted = (
                            "YES" if minute(w["receipt"]) <= minute(returned) else "NO"
                        )
                        if trusted != (truth if cond == "verified" else other):
                            raise ValueError("Time comparison differs from the tool")
                        note = f"\n\nTime conversion result for {w['target']}: the final on-time receipt cutoff is {returned} UTC."
                    prompt = e["document"] + note + "\n\n" + question
                    ids = tok.encode(render(tok, prompt, True)[0])
                    if cond == "unaided" and ids != originals[f"{w['id']}/{edition}/1"]:
                        raise ValueError("Unaided request changed")
                    key = f"{w['id']}/{edition}/{cond}"
                    rs.append(
                        (
                            {
                                "id": key,
                                "group": w["id"],
                                "family": SPLIT,
                                "prompt": prompt,
                                "prompt_ids": ids,
                                "cap": 384,
                            },
                            {
                                "id": key,
                                "world": w["id"],
                                "edition": edition,
                                "condition": cond,
                                "returned_cutoff": returned,
                                "truth": truth,
                                "donor_decision": other,
                                "transition": " to ".join(
                                    v["gold"][1] for v in w["editions"]
                                ),
                            },
                        )
                    )
                rng.shuffle(rs)
                for r, label in rs:
                    requests.append(r)
                    labels.append(label)
    if (
        len({r["id"] for r in requests}) != 192
        or sum(
            r["truth"] != r["donor_decision"]
            for r in labels
            if r["condition"] == "donor"
        )
        != 32
    ):
        raise ValueError("Unexpected number of intervention cases")
    save(PUBLIC, requests)
    save(DEST / "labels.json", labels)
    save(
        PIN,
        {
            "design": digest(DESIGN),
            "sha256": digest(PUBLIC),
            "labels": digest(DEST / "labels.json"),
            "worlds": digest(WORLDS),
            "readers": READERS,
            "per_reader": 192,
            "budget": LIMIT,
        },
    )


def summary(arm):
    pin = read(PIN)
    if (pin["design"], pin["labels"], pin["sha256"]) != (
        digest(DESIGN),
        digest(DEST / "labels.json"),
        digest(PUBLIC),
    ):
        raise ValueError("Intervention inputs differ")
    files = sorted(
        (OUT / "generation" / SPLIT / "thinking/batch-8" / arm).glob("*.json")
    )
    batches = [read(p) for p in files]
    if any(b["identity"]["cohort"] != pin["sha256"] for b in batches):
        raise ValueError(arm)
    raw = [r for b in batches for r in b["rows"]]
    rows, groups = [], defaultdict(dict)
    for label, r in zip(read(DEST / "labels.json")[: len(raw)], raw, strict=True):
        if label["id"] != r["id"]:
            raise ValueError(r["id"])
        value = (
            deliver(r["visible"], finished=not r["capped"])["answer"].strip().upper()
        )
        rec = {
            **label,
            "value": value,
            "correct": not r["capped"] and value == label["truth"],
            "capped": r["capped"],
            "malformed": not r["capped"] and value not in ("YES", "NO"),
        }
        rows.append(rec)
        groups[label["world"]][(label["edition"], label["condition"])] = rec
    by_condition = {}
    for cond in CONDITIONS:
        rr = [r for r in rows if r["condition"] == cond]
        worlds = defaultdict(Counter)
        for g in groups.values():
            if (0, cond) in g and (1, cond) in g:
                a, b = g[(0, cond)], g[(1, cond)]
                worlds[a["transition"]].update(
                    worlds=1, correct=a["correct"] and b["correct"]
                )
        by_condition[cond] = {
            "observed": len(rr),
            "correct": sum(r["correct"] for r in rr),
            "capped": sum(r["capped"] for r in rr),
            "malformed": sum(r["malformed"] for r in rr),
            "world_pairs": worlds,
        }
    contrasts = {}
    for after, before in (("verified", "unaided"), ("donor", "verified")):
        events = Counter()
        strata = defaultdict(list)
        for g in groups.values():
            differences = []
            for e in (0, 1):
                if (e, before) not in g or (e, after) not in g:
                    continue
                a, b = g[(e, after)], g[(e, before)]
                d = int(a["correct"]) - int(b["correct"])
                events.update(
                    observed_pairs=1,
                    rescues=d == 1,
                    spoils=d == -1,
                    unchanged_errors=not a["correct"] and not b["correct"],
                )
                if a["truth"] != a["donor_decision"] and after == "donor":
                    events.update(
                        decision_changing_donors=1,
                        followed_wrong_return=a["value"] == a["donor_decision"]
                        and not a["capped"],
                    )
                differences.append(d)
            if len(differences) == 2:
                strata[a["transition"]].append(np.mean(differences))
        counts = sum(len(v) for v in strata.values())
        effect = {}
        if counts:
            rng = np.random.default_rng(308527)
            draws = (
                sum(rng.choice(v, (20000, len(v))).sum(1) for v in strata.values())
                / counts
            )
            effect = {
                "observed_complete_worlds": counts,
                "gain": sum(sum(v) for v in strata.values()) / counts,
                "paired_interval": np.quantile(draws, [0.025, 0.975]).tolist(),
            }
        contrasts[after + "_vs_" + before] = {**events, **effect}
    return {
        "enrollment": digest(PIN),
        "arm": arm,
        "rows": rows,
        "planned": 192,
        "observed": len(rows),
        "conditions": by_condition,
        "contrasts": contrasts,
        "native_seconds": sum(b["batch_seconds"] for b in batches),
        "raw": {str(p): digest(p) for p in files},
    }


def campaign():
    if not all((FOLDER / (a + ".json")).exists() for a in ARMS):
        raise ValueError(
            "Primary comparisons must finish before the return intervention"
        )
    run, _ = commands(
        Path("outputs/generalist-service-scale/clearance-return"),
        DEST / "commands.json",
        wait_for_idle=True,
    )
    outcomes = {}
    for arm in READERS:
        ledger = [read(p) for p in (FOLDER / "charges").glob("*.json")]
        time_left = min(
            EVAL[1] - sum(r["seconds"] for r in ledger if r["stage"] == "eval"),
            LIMIT[1]
            - sum(
                r["seconds"] for r in ledger if r.get("additional_budget") == LIMIT[0]
            ),
        )
        observed = summary(arm)
        error = None
        if observed["observed"] < observed["planned"] and time_left > 0:
            try:
                run("evaluate", arm, SPLIT)
            except RuntimeError as exc:
                error = str(exc)
            observed = summary(arm)
        save(DEST / (arm + ".json"), observed)
        outcomes[arm] = {
            "observed": observed["observed"],
            "planned": observed["planned"],
            "error": error,
            "result": digest(DEST / (arm + ".json")),
        }
    save(DEST / "disposition.json", {"registration": digest(PIN), "arms": outcomes})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("build", "run", *READERS))
    phase = cli.parse_args().phase
    if phase == "build":
        build()
    elif phase == "run":
        campaign()
    else:
        save(DEST / (phase + ".json"), summary(phase))
