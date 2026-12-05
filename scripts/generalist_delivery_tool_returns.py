"""Measure sensitivity to true and false calculator returns after training on paired sources."""

import argparse
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import paired
from scripts.generalist_campaign import commands
from scripts.generalist_delivery_pairs import ACTORS, FOLDER
from scripts.generalist_material import ROOT, OUT

DESIGN = ROOT / "delivery-tool-returns.md"
ENROLL = ROOT / "delivery-tool-returns.json"
RESULTS = OUT / "finance-interventions"
LIMIT = 180


def enroll():
    save(
        ENROLL,
        dict(
            design=digest(DESIGN),
            sources=digest(ROOT / "finance-interventions.json"),
            comparators={a: digest(RESULTS / (a + ".json")) for a in ACTORS[:2]},
        ),
    )


def report(arms):
    pin = read(ENROLL)
    if (
        digest(DESIGN) != pin["design"]
        or digest(ROOT / "finance-interventions.json") != pin["sources"]
    ):
        raise ValueError("Changed intervention registration")
    joint = {}
    sensitivity = {}
    details = {}
    for arm in arms:
        path = RESULTS / (arm + ".json")
        sha = digest(path)
        if arm in pin["comparators"] and sha != pin["comparators"][arm]:
            raise ValueError("Different original comparator")
        d = read(path)
        rows = {
            kind: {r["source"]: r for r in d["rows"] if r["condition"] == kind}
            for kind in ("correct-return", "wrong-return")
        }
        true, false = rows.values()
        if len(true) != 28 or true.keys() != false.keys():
            raise ValueError("Expected the same 28 independently checked reports")
        joint[arm] = {
            k: all(r["completed"] and r["correct"] for r in (true[k], false[k]))
            for k in true
        }
        sensitivity[arm] = {
            k: true[k]["completed"]
            and true[k]["correct"]
            and false[k]["completed"]
            and false[k]["follows_wrong"]
            for k in true
        }
        details[arm] = dict(
            source=sha,
            complete=sum(joint[arm].values()),
            both_followed=sum(sensitivity[arm].values()),
            groups=joint[arm],
            both_followed_groups=sensitivity[arm],
            stages=d["summary"],
            seconds=d["service_seconds"],
        )
    deltas = {
        f"{a}-vs-{b}": paired(joint[a], joint[b])
        for i, a in enumerate(arms)
        for b in arms[:i]
    }
    practical = read(RESULTS / "public-calculator.json")
    out = dict(
        enrollment=digest(ENROLL),
        states=details,
        paired=deltas,
        direct_reference=digest(RESULTS / "public-calculator.json"),
        direct_results=practical["summary"],
    )
    if arms == ACTORS:
        effect = deltas[f"{ACTORS[-1]}-vs-{ACTORS[-2]}"]
        out["material_transfer"] = effect["gain"] >= 0.05 and effect["interval"][0] > 0
    save(
        FOLDER
        / ("tool-returns.json" if arms == ACTORS else "tool-return-controls.json"),
        out,
    )
    print(
        {k: (v["complete"], v["both_followed"]) for k, v in details.items()}, flush=True
    )


def run():
    run, _ = commands(
        Path("outputs/generalist-delivery-tool-returns"),
        FOLDER / "tool-return-commands.json",
    )
    for arm in ACTORS[2:]:
        run("evaluate", arm, "finance-interventions")
        run("finance", arm)
    report(ACTORS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("enroll", "controls", "run", "report"))
    action = parser.parse_args().phase
    {
        "enroll": enroll,
        "controls": lambda: report(ACTORS[:2]),
        "run": run,
        "report": lambda: report(ACTORS),
    }[action]()
