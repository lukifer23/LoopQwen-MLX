"""Compile the two published shift-handoff forms to UTC cutoff minutes on macOS."""

import hashlib
import os
import re
import subprocess
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

RULES = {
    "A desk must receive the packet by opening time minus preparation. Subtract the AMBER clearance as well for an AMBER desk. BLUE desks skip clearance. Receipt at cutoff counts as on time.",
    "Work back from opening. Allow preparation at both desks. Allow the published clearance interval only where the register says AMBER. A packet arriving at the last allowed minute qualifies.",
}
DEADLINES = (
    r"What is the last on-time UTC receipt for (\w+)\? Return UTC HH:MM\.",
    r"Give the UTC cutoff for (\w+) as HH:MM\.",
    r"At (\w+), when does eligibility end in UTC\? Answer HH:MM\.",
    r"When must (\w+) have its packet\? Return HH:MM in UTC\.",
)
DECISIONS = (
    r"A packet for (\w+) arrived at (\d\d:\d\d) UTC\. Is it on time\? Return YES or NO\.",
    r"Can (\w+) accept a (\d\d:\d\d) UTC submission under this edition\? Reply YES or NO\.",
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


DESK = re.compile(
    r"Desk (\w+) \| (AMBER|BLUE) \| opens (\d{4}-\d\d-\d\d \d\d:\d\d) (\S+) \| UTC([+-])(\d\d):(\d\d) \| preparation (\d+) min"
)


def compile_schedule(document):
    rows = document.splitlines()
    if len(rows) != 5 or rows[1] not in RULES:
        raise ValueError("Unrecognized clearance policy")
    header = re.fullmatch(
        r"Shift handoff card for (\d{4}-\d\d-\d\d)\. Edition \d+\.", rows[0]
    )
    clearance = re.fullmatch(r"AMBER clearance (\d+) min\.", rows[2])
    if not header or not clearance:
        raise ValueError("Expected a dated handoff card and a clearance interval")
    day = date.fromisoformat(header[1])
    cutoffs = {}
    for row in rows[3:]:
        match = DESK.fullmatch(row)
        if not match:
            raise ValueError("Unrecognized desk row")
        desk, flag, local, zone, sign, h, m, prep = match.groups()
        if desk in cutoffs or int(h) >= 24 or int(m) >= 60:
            raise ValueError("Duplicate desk or invalid offset")
        tz = ZoneInfo(zone)
        epoch = bsd_epoch(local, zone)
        published = (1 if sign == "+" else -1) * (60 * int(h) + int(m))
        actual = datetime.fromtimestamp(epoch * 60, tz)
        if (
            actual.strftime("%Y-%m-%d %H:%M") != local
            or actual.utcoffset().total_seconds() != published * 60
        ):
            raise ValueError(
                "Published local time or offset disagrees with the named zone"
            )
        cutoff = epoch - int(prep) - (int(clearance[1]) if flag == "AMBER" else 0)
        if datetime.fromtimestamp(cutoff * 60, UTC).date() != day:
            raise ValueError(
                "An HH:MM question requires a cutoff on the card's UTC date"
            )
        cutoffs[desk] = cutoff % 1440
    return {
        "kind": "calendar-cutoffs-v1",
        "source_sha256": hashlib.sha256(document.encode()).hexdigest(),
        "cutoffs": cutoffs,
    }


def answer(state, question):
    if state["kind"] != "calendar-cutoffs-v1":
        raise ValueError("Unknown cutoff representation")
    for pattern in (*DEADLINES, *DECISIONS):
        match = re.fullmatch(pattern, question)
        if match and match[1] in state["cutoffs"]:
            cutoff = state["cutoffs"][match[1]]
            if len(match.groups()) == 1:
                return hh(cutoff)
            if int(match[2][:2]) < 24 and int(match[2][-2:]) < 60:
                return "YES" if minute(match[2]) <= cutoff else "NO"
    return "UNKNOWN"
