"""Fit and adjudicate both continuations using every enrolled source and ordinary request."""

from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_anchor_data import ACTORS, DESIGN, FOLDER, MODES
from scripts.generalist_calculator_results import FOLDER as EXHIBITS
from scripts.generalist_calculator_results import PARENT, paired
from scripts.generalist_campaign import commands
from scripts.generalist_material import OUT
from scripts.generalist_select import evidence

PROGRAM = "calculator-program-12031-2048-q8"
PROTOCOL = "thinking-calculator"


def summary():
    candidates = {}
    for arm in ACTORS:
        reference = (
            OUT
            / "comparison/development"
            / PROTOCOL
            / (arm + "-vs-" + PARENT + ".json")
        )
        lang = read(reference)
        old = read(
            OUT
            / "comparison/development"
            / PROTOCOL
            / (arm + "-vs-" + PROGRAM + ".json")
        )
        retention = evidence(arm)
        base = read(OUT / "comparison/development" / PROTOCOL / (arm + ".json"))
        groups = {}
        for split in ("exhibits", "calculator-tatqa"):
            source = EXHIBITS / split
            current = read(source / (arm + ".json"))
            former = read(source / (PROGRAM + ".json"))
            groups[split] = dict(
                count=sum(current["complete"].values()),
                groups=len(current["complete"]),
                effect=paired(current["complete"], former["complete"]),
            )
        candidates[arm] = dict(
            original=retention,
            vs_preference={k: lang[k] for k in ("primary", "screen", "service")},
            vs_program={k: old[k] for k in ("primary", "screen", "service")},
            exhibits=groups,
            vs_base={k: base[k] for k in ("primary", "screen", "service")},
            retained=retention["prose_ok"]
            and base["primary"]["quality_threshold"]
            and base["screen"]["quality_threshold"]
            and base["service"]["speed_threshold"]
            and all(lang[k]["interval"][0] > -0.03 for k in ("primary", "screen"))
            and all(s["effect"]["interval"][0] > -0.03 for s in groups.values()),
        )
    control, new = ACTORS
    match = read(
        OUT / "comparison/development" / PROTOCOL / (new + "-vs-" + control + ".json")
    )
    eligible = (
        candidates[new]["retained"]
        and match["screen"]["macro_gain"] >= 0.05
        and match["screen"]["interval"][0] > 0
    )
    save(
        FOLDER / "result.json",
        dict(
            design=digest(DESIGN),
            actors=candidates,
            matched=match,
            eligible_for_replication=eligible,
        ),
    )
    print("Eligible for replication:", eligible, flush=True)


def campaign():
    run, grade = commands(Path("outputs/generalist-anchor"), FOLDER / "commands.json")
    if not (FOLDER / "teacher.json").is_file():
        run("anchor_fit", "soft")
    failures = {}
    for mode, arm in zip(MODES, ACTORS, strict=True):
        try:
            tag = arm.removesuffix("-q8")
            run("anchor_fit", mode)
            run("recovery", tag)
            run("lineage_storage", tag)
            grade(arm)
            run("compare", arm, "development")
            run("calculator_results", "ordinary", "--arm", arm)
            for m in ("score", "content"):
                run(m, arm, "development", "--protocol", PROTOCOL)
            for comparator in ("base", PARENT, PROGRAM):
                run(
                    "compare",
                    arm,
                    "development",
                    "--protocol",
                    PROTOCOL,
                    "--control",
                    comparator,
                )
            for split, phase in (
                ("calculator-exhibits", "exhibits"),
                ("calculator-tatqa", "transfer"),
            ):
                run("evaluate", arm, split)
                run("calculator_results", phase, "--arm", arm)
            run("retention", arm)
            run("retention_effects", arm, "base")
        except RuntimeError as exc:
            failures[mode] = str(exc)
    save(FOLDER / "disposition.json", dict(design=digest(DESIGN), failures=failures))
    if failures:
        raise RuntimeError(failures)
    run(
        "compare",
        ACTORS[1],
        "development",
        "--protocol",
        PROTOCOL,
        "--control",
        ACTORS[0],
    )
    summary()


if __name__ == "__main__":
    campaign()
