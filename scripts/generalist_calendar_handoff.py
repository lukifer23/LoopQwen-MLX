"""Generate and independently execute a fresh two-desk clearance policy."""

import argparse
import os
import random
import re
import subprocess
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

from transformers import AutoTokenizer

from loopqwen.generalist_calculator import deliver
from loopqwen.generate_cli import render
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_calculator_results import paired
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_operand_data import ARMS, FOLDER

SPLIT = "calendar-handoff"
DESIGN = ROOT / (SPLIT + ".md")
PIN = DESIGN.with_suffix(".json")
PUBLIC = DATA / (SPLIT + ".json")
DEST = FOLDER / "calendar"
WORLDS = DEST / "worlds.json"
READERS = ("base", *ARMS)
ZONES = (
    "America/Chicago",
    "America/Toronto",
    "America/Denver",
    "Europe/London",
    "Europe/Paris",
    "Asia/Kolkata",
    "Australia/Adelaide",
    "Asia/Tokyo",
)
NAMES = (
    "Rowan",
    "Olive",
    "Kestrel",
    "Saffron",
    "Cedar",
    "Larch",
    "Juniper",
    "Indigo",
    "Plover",
    "Maple",
    "Alder",
    "Birch",
)


def hh(minutes):
    return f"{(minutes // 60) % 24:02d}:{minutes % 60:02d}"


def minute(clock):
    h, m = map(int, clock.split(":"))
    return 60 * h + m


def bsd_epoch(local, zone):
    result = subprocess.check_output(
        ["/bin/date", "-j", "-f", "%Y-%m-%d %H:%M", local, "+%s"],
        env=dict(os.environ, TZ=zone),
        text=True,
    )
    return int(result) // 60


def parse(doc):
    clearance = int(re.search(r"AMBER clearance (\d+) min", doc)[1])
    rows = re.findall(
        r"Desk (\w+) \| (AMBER|BLUE) \| opens (\d{4}-\d\d-\d\d \d\d:\d\d) (\S+) \| UTC([+-])(\d\d):(\d\d) \| preparation (\d+) min",
        doc,
    )
    cutoffs = {}
    for desk, flag, local, zone, sign, h, m, prep in rows:
        epoch = bsd_epoch(local, zone)
        printed = minute(local.split()[1]) - (1 if sign == "+" else -1) * (
            int(h) * 60 + int(m)
        )
        if printed % 1440 != epoch % 1440:
            raise ValueError("Printed offset disagrees with BSD date")
        cutoffs[desk] = (
            epoch - int(prep) - (clearance if flag == "AMBER" else 0)
        ) % 1440
    if len(cutoffs) != 2:
        raise ValueError("Incomplete schedule")
    return cutoffs


def row(desk, flag, when, zone, prep):
    local = when.astimezone(ZoneInfo(zone))
    offset = int(local.utcoffset().total_seconds() / 60)
    out = f"Desk {desk} | {flag} | opens {local:%Y-%m-%d %H:%M} {zone} | UTC{'+' if offset >= 0 else '-'}{hh(abs(offset))} | preparation {prep} min"
    return out


def build():
    rng = random.Random(220349)
    worlds = []
    public = []
    labels = [(False, True), (True, False), (True, True), (False, False)] * 8
    rng.shuffle(labels)
    tok = AutoTokenizer.from_pretrained(local_snapshot(), local_files_only=True)
    for ix, (a, b) in enumerate(labels):
        day = date(2027, 1, 1) + timedelta(days=ix * 10)
        desks = rng.sample(NAMES, 2)
        zones = rng.sample(ZONES, 2)
        opening = [rng.randrange(400, 1100), rng.randrange(400, 1100)]
        prep = rng.sample(range(13, 47), 2)
        low = rng.randrange(12, 31)
        high = low + rng.randrange(9, 32)
        reverse = (not a and b) or (a == b and ix % 2 == 0)
        holds = (high, low) if reverse else (low, high)
        cut = [opening[0] - prep[0] - v for v in holds]
        if a != b:
            receipt = max(cut) if ix % 2 == 0 else min(cut) + 1
        elif a:
            receipt = min(cut) - (0 if ix % 2 else rng.randrange(1, 11))
        else:
            receipt = max(cut) + rng.randrange(1, 12)
        if tuple(receipt <= v for v in cut) != (a, b):
            raise ValueError("Transition not realized")
        utc = datetime.combine(day, datetime.min.time(), tzinfo=UTC)
        rows = [
            row(desk, flag, utc + timedelta(minutes=t), zone, lead)
            for desk, flag, t, zone, lead in zip(
                desks, ("AMBER", "BLUE"), opening, zones, prep, strict=True
            )
        ]
        if ix % 2:
            rows.reverse()
        editions = []
        for edition, hold in enumerate(holds):
            rule = (
                "A desk must receive the packet by opening time minus preparation. Subtract the AMBER clearance as well for an AMBER desk. BLUE desks skip clearance. Receipt at cutoff counts as on time."
                if ix % 2 == 0
                else "Work back from opening. Allow preparation at both desks. Allow the published clearance interval only where the register says AMBER. A packet arriving at the last allowed minute qualifies."
            )
            doc = (
                f"Shift handoff card for {day}. Edition {edition + 1}.\n{rule}\nAMBER clearance {hold} min.\n"
                + "\n".join(rows)
            )
            parsed = parse(doc)
            stable = opening[1] - prep[1]
            if parsed != {desks[0]: cut[edition], desks[1]: stable}:
                raise ValueError("Independent public solver differs")
            questions = (
                f"What is the last on-time UTC receipt for {desks[0]}? Return UTC HH:MM.",
                f"A packet for {desks[0]} arrived at {hh(receipt)} UTC. Is it on time? Return YES or NO.",
                f"Give the UTC cutoff for {desks[1]} as HH:MM.",
            )
            if ix % 2:
                questions = (
                    f"At {desks[0]}, when does eligibility end in UTC? Answer HH:MM.",
                    f"Can {desks[0]} accept a {hh(receipt)} UTC submission under this edition? Reply YES or NO.",
                    f"When must {desks[1]} have its packet? Return HH:MM in UTC.",
                )
            answers = [
                hh(cut[edition]),
                "YES" if receipt <= cut[edition] else "NO",
                hh(stable),
            ]
            for q, (question, gold) in enumerate(zip(questions, answers, strict=True)):
                key = f"handoff-{ix:02d}/{edition}/{q}"
                text = doc + "\n\n" + question
                public.append(
                    {
                        "id": key,
                        "group": f"handoff-{ix:02d}",
                        "family": "calendar-handoff",
                        "prompt": text,
                        "prompt_ids": tok.encode(render(tok, text, True)[0]),
                        "cap": 384,
                    }
                )
            editions.append({"document": doc, "questions": questions, "gold": answers})
        worlds.append(
            {
                "id": f"handoff-{ix:02d}",
                "target": desks[0],
                "control": desks[1],
                "receipt": hh(receipt),
                "editions": editions,
            }
        )
    save(WORLDS, worlds)
    save(PUBLIC, public)
    shortcut = Counter()
    transitions = Counter()
    for w in worlds:
        old, new = w["editions"]
        transitions[old["gold"][1] + " to " + new["gold"][1]] += 1
        shortcut["stale_original_correct"] += 3 + sum(
            x == y for x, y in zip(old["gold"], new["gold"], strict=True)
        )
        shortcut["stale_original_complete"] += old["gold"] == new["gold"]
        for e in (old, new):
            for site, gold in zip(
                (w["target"], w["control"]), e["gold"][::2], strict=True
            ):
                local = re.search(
                    rf"Desk {site} \| .*? opens \S+ (\d\d:\d\d)", e["document"]
                )[1]
                shortcut["copy_local_cutoff"] += local == gold
            shortcut["always_yes"] += e["gold"][1] == "YES"
            shortcut["always_no"] += e["gold"][1] == "NO"
    if (
        len(public) != 192
        or set(transitions.values()) != {8}
        or len({tuple(r["prompt_ids"]) for r in public}) != 192
    ):
        raise ValueError("Unbalanced transfer cohort")
    save(
        PIN,
        {
            "design": digest(DESIGN),
            "worlds": digest(WORLDS),
            "sha256": digest(PUBLIC),
            "requests": 192,
            "sources": 32,
            "transitions": transitions,
            "shortcuts": shortcut,
            "executable_public_solver": {"answers": 192, "complete": 32},
            "readers": READERS,
        },
    )
    print(transitions, shortcut, flush=True)


def available(arm):
    pin = read(PIN)
    if pin["worlds"] != digest(WORLDS) or pin["sha256"] != digest(PUBLIC):
        raise ValueError("Cohort changed")
    gold = {
        f"{w['id']}/{e}/{q}": v
        for w in read(WORLDS)
        for e, row in enumerate(w["editions"])
        for q, v in enumerate(row["gold"])
    }
    batches = [
        read(p)
        for p in sorted(
            (OUT / "generation" / SPLIT / "thinking/batch-8" / arm).glob("*.json")
        )
    ]
    rs = [r for b in batches for r in b["rows"]]
    if [r["id"] for r in rs] != list(gold)[: len(rs)] or any(
        b["identity"]["cohort"] != digest(PUBLIC) for b in batches
    ):
        raise ValueError("Transfer prefix or cohort differs")
    decisions = {}
    results = []
    for r in rs:
        a = deliver(r["visible"], finished=not r["capped"])
        value = a["answer"].strip().upper()
        hit = not r["capped"] and value == gold[r["id"]]
        decisions.setdefault(r["group"], []).append(hit)
        results.append(
            {
                "id": r["id"],
                "gold": gold[r["id"]],
                "action": a,
                "correct": hit,
                "capped": r["capped"],
            }
        )
    complete = {s: all(v) for s, v in decisions.items() if len(v) == 6}
    return {
        "enrollment": digest(PIN),
        "rows": results,
        "complete": complete,
        "correct": sum(r["correct"] for r in results),
        "capped": sum(r["capped"] for r in results),
        "native_seconds": sum(b["batch_seconds"] for b in batches),
    }


def analyze(arm):
    summary = available(arm)
    if len(summary["rows"]) != 192 or len(summary["complete"]) != 32:
        raise ValueError("Incomplete transfer responses")
    if arm != "base":
        summary["vs_base"] = paired(
            summary["complete"], read(DEST / "base.json")["complete"]
        )
    save(DEST / (arm + ".json"), summary)
    print(
        arm,
        summary["correct"],
        sum(summary["complete"].values()),
        summary["native_seconds"],
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("build", *READERS))
    phase = cli.parse_args().phase
    build() if phase == "build" else analyze(phase)
