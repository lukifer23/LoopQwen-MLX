"""Score actual edit direction, preserved answers and changes of an unaffected desk."""

import re
from collections import Counter, defaultdict

import numpy as np

from loopqwen.calendar_policy import minute
from loopqwen.io import digest, read, save
from scripts.generalist_calendar_handoff import (
    DEST,
    PIN,
    READERS,
    WORLDS,
    available,
)
from scripts.generalist_operand_demo import DEST as INSTALLED


def world_result(w, rows):
    by_fork = [
        [rows[f"{w['id']}/{edition}/{i}"] for i in range(3)] for edition in range(2)
    ]
    before, after = by_fork
    labels = [r["gold"] for r in (before[1], after[1])]
    gold = [e["gold"] for e in w["editions"]]
    if [[v["gold"] for v in side] for side in by_fork] != gold:
        raise ValueError(w["id"])
    answers = [
        [r["action"]["answer"].strip().upper() if not r["capped"] else "" for r in side]
        for side in by_fork
    ]
    same = [bool(a and b and a == b) for a, b in zip(*answers, strict=True)]

    def clock(x):
        return minute(x) if re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", x) else None

    times = [clock(a[0]) for a in answers]
    direction = all(t is not None for t in times) and np.sign(
        times[1] - times[0]
    ) == np.sign(minute(gold[1][0]) - minute(gold[0][0]))
    pair_ok = [
        bool(v["correct"] and r["correct"]) for v, r in zip(*by_fork, strict=True)
    ]
    flags = {
        "complete": all(pair_ok),
        "edited_cutoffs_correct": pair_ok[0],
        "decisions_correct": pair_ok[1],
        "control_cutoffs_correct": pair_ok[2],
        "deadline_direction_correct": bool(direction),
        "control_answer_identical_nonempty": same[2],
        "control_spoiled_by_edit": before[2]["correct"] and not after[2]["correct"],
        "control_rescued_by_edit": not before[2]["correct"] and after[2]["correct"],
    }
    return {
        "world": w["id"],
        "transition": " to ".join(labels),
        "answers": answers,
        "gold": gold,
        "events": flags,
        "capped": sum(r["capped"] for side in by_fork for r in side),
    }


def report():
    worlds = read(WORLDS)
    arms = {}
    for a in READERS:
        path = DEST / (a + ".json")
        d = available(a)
        if path.exists() and any(read(path)[k] != v for k, v in d.items()):
            raise ValueError(a)
        requests = {r["id"]: r for r in d["rows"]}
        cases = [world_result(w, requests) for w in worlds if w["id"] in d["complete"]]
        events = Counter()
        strata = defaultdict(Counter)
        for r in cases:
            events.update(r["events"])
            strata[r["transition"]].update(**r["events"], worlds=1)
        if events["complete"] != sum(d["complete"].values()):
            raise ValueError(a)
        arms[a] = {
            "complete_score_file": digest(path) if path.exists() else None,
            "observed_requests": len(requests),
            "planned_requests": 192,
            "observed_six_fork_worlds": len(cases),
            "planned_worlds": len(worlds),
            "worlds": cases,
            "events": events,
            "transitions": strata,
            "correct": d["correct"],
            "capped": d["capped"],
            "seconds": d["native_seconds"],
        }
        demo = INSTALLED / (a + ".json")
        if demo.exists():
            rec = read(demo)
            arms[a]["installed"] = {
                "replies": [r["reply"]["answer"] for r in rec["replies"]],
                "correct": sum(r["correct"] for r in rec["replies"]),
                "completed": sum(r["reply"]["finished"] for r in rec["replies"]),
                "seconds": sum(v["seconds"] for v in rec["commands"]),
                "record": digest(demo),
            }
    save(
        DEST / "effects.json",
        {
            "enrollment": digest(PIN),
            "planned": READERS,
            "arms": arms,
            "source_unit": "One six-request calendar. The control answer must be correct under both editions for control_cutoffs_correct. An identical but wrong answer appears only under control_answer_identical_nonempty.",
        },
    )


if __name__ == "__main__":
    report()
