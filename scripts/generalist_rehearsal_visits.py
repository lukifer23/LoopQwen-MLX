"""Measure the physical second attention visit at two independently fitted shared releases."""

import argparse
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_anchor_data import ACTORS, FOLDER
from scripts.generalist_calculator_results import paired, rows_for
from scripts.generalist_campaign import commands
from scripts.generalist_material import DATA, ROOT
from scripts.generalist_rehearsal_repeat import ARM

ARMS = (ACTORS[0], ARM)
ONCE = tuple(arm + "-once" for arm in ARMS)
LIMIT = ("generalist-rehearsal-visits", 520)
DESIGN = ROOT / "rehearsal-visits.md"
PIN = DESIGN.with_suffix(".json")
SPLITS = ("development", "calculator-exhibits", "calculator-tatqa")


def setup():
    return {
        "design": digest(DESIGN),
        "cohorts": {k: digest(DATA / (k + ".json")) for k in SPLITS},
        "arms": list(ARMS),
        "serving": digest(Path("loopqwen/generalist_release.py")),
        "topology": digest(Path("loopqwen/generalist.py")),
    }


def analyze():
    from scripts.generalist_anchor_workload import workload

    results = {}
    for loop, once in zip(ARMS, ONCE, strict=True):
        work_loop, baseline = workload(loop)
        work_once, bypass = workload(once)
        effects = {k: paired(work_once[k], work_loop[k]) for k in work_loop}
        equal = {}
        for split in SPLITS:

            def tokens(arm, split):
                batches = list(rows_for(arm, split))
                if any(
                    b["identity"]["cohort"] != read(PIN)["cohorts"][split]
                    for _, b in batches
                ):
                    raise ValueError("Visits served different sources")
                return {
                    r["id"]: (r["ids"], r["capped"])
                    for _, b in batches
                    for r in b["rows"]
                }

            two, one = tokens(loop, split), tokens(once, split)
            if (
                two.keys() != one.keys()
                or len(two)
                != {
                    "development": 224,
                    "calculator-exhibits": 256,
                    "calculator-tatqa": 208,
                }[split]
            ):
                raise ValueError("Different native enrollments")
            equal[split] = {
                "same": sum(one[k] == two[k] for k in two),
                "total": len(two),
            }
        ratio = bypass["total_seconds"] / baseline["total_seconds"]
        results[loop] = {
            "loop": baseline,
            "bypass": bypass,
            "quality": effects,
            "equal_tokens_and_stop": equal,
            "relative_seconds": ratio,
            "passed": ratio <= 0.9
            and all(r["interval"][0] > -0.03 for r in effects.values()),
        }
    save(
        FOLDER / "visit-effects.json",
        {
            "enrollment": digest(PIN),
            "arms": results,
            "replicated_systems_win": all(r["passed"] for r in results.values()),
        },
    )


def campaign():
    if read(PIN) != setup():
        raise ValueError("Unexpected physical visit intervention")
    run, grade = commands(
        Path("outputs/generalist-rehearsal-visits"), FOLDER / "visit-commands.json"
    )
    for once, loop in zip(ONCE, ARMS, strict=True):
        grade(once)
        run("calculator_results", "ordinary", "--arm", once)
        for m in ("score", "content"):
            run(m, once, "development", "--protocol", "thinking-calculator")
        run(
            "compare",
            once,
            "development",
            "--protocol",
            "thinking-calculator",
            "--control",
            loop,
        )
        for split, phase in zip(SPLITS[1:], ("exhibits", "transfer"), strict=True):
            run("evaluate", once, split)
            run("calculator_results", phase, "--arm", once)
    analyze()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("enroll", "run", "report"))
    phase = p.parse_args().phase
    if phase == "enroll":
        save(PIN, setup())
    elif phase == "report":
        analyze()
    else:
        campaign()
