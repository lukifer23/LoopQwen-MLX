"""Prioritize the registered four-reader comparison under its shared native time limit."""

import argparse
from pathlib import Path

from loopqwen.io import read, save
from scripts.generalist_calculator_results import FOLDER as EXHIBITS
from scripts.generalist_campaign import commands
from scripts.generalist_operand_data import ARMS, FOLDER, OUT, SOURCE
from scripts.generalist_report_context import analyze as expanded

LONG = "thinking-long-calculator"
PARENT = SOURCE.stem + "-q8"


def runner(arm):
    return commands(
        Path("outputs/generalist-operand") / arm, FOLDER / (arm + "-commands.json")
    )


def delivered(arm, run):
    run("calculator_results", "ordinary-long", "--arm", arm)
    for scorer in ("score", "content"):
        run(scorer, arm, "development", "--protocol", LONG)


def primary():
    available = [
        a
        for a in ARMS
        if SOURCE.with_name(a.removesuffix("-q8") + ".safetensors").is_file()
    ]
    if not available:
        raise ValueError("No completed release")
    for arm in available:
        p = OUT / "comparison/development" / LONG / (arm + "-vs-" + PARENT + ".json")
        if not p.exists():
            run, grade = runner(arm)
            grade(arm, "thinking-long")
            run(
                "compare",
                arm,
                "development",
                "--protocol",
                "thinking-long",
                "--control",
                "base",
            )
            delivered(arm, run)
            for control in ("base", PARENT):
                run(
                    "compare",
                    arm,
                    "development",
                    "--protocol",
                    LONG,
                    "--control",
                    control,
                )
    for arm in available:
        run, _ = runner(arm)
        tag = arm.removesuffix("-q8")
        if not (OUT / "storage" / (tag + ".json")).exists():
            run("recovery", tag)
            run("lineage_storage", tag)
        if not (OUT / "retention-effects" / (arm + "-vs-base.json")).exists():
            run("retention", arm)
            run("retention_effects", arm, "base")
    for split, phase, folder in (
        ("calculator-exhibits", "exhibits", "exhibits"),
        ("calculator-tatqa", "transfer", "calculator-tatqa"),
    ):
        for arm in available:
            if not (EXHIBITS / folder / (arm + ".json")).exists():
                run, _ = runner(arm)
                run("evaluate", arm, split)
                run("calculator_results", phase, "--arm", arm)
    return available


def supplements():
    from scripts.generalist_calendar_handoff import DEST as CALENDAR
    from scripts.generalist_calendar_handoff import READERS
    from scripts.generalist_operand_demo import DEST as INSTALLED
    from scripts.generalist_operand_demo import READERS as DEMOS
    from scripts.generalist_operand_probe import PROBE
    from scripts.generalist_operand_probe import READERS as PROBED

    ledger = FOLDER / "early-supplements.json"
    attempts = read(ledger) if ledger.exists() else {}
    run, _ = runner("priority-supplements")
    for phase, readers, directory in (
        ("installed", DEMOS, INSTALLED),
        ("calendar", READERS, CALENDAR),
        ("probe", PROBED, PROBE),
    ):
        for arm in readers:
            key = phase + "/" + arm
            if (directory / (arm + ".json")).exists() or key in attempts:
                continue
            try:
                if phase == "calendar":
                    run("evaluate", arm, "calendar-handoff")
                    run("calendar_handoff", arm)
                elif phase == "probe":
                    run("operand_probe", arm)
                else:
                    run("operand_demo", arm)
            except RuntimeError as err:
                attempts[key] = {"finished": False, "error": str(err)}
            else:
                attempts[key] = {"finished": True}
            save(ledger, attempts)


def secondary(arm):
    run, grade = runner(arm)
    # Each remaining request uses its original generation and scoring protocol.
    if not (
        OUT / "comparison/development/thinking-calculator" / (arm + ".json")
    ).exists():
        grade(arm)
        run("compare", arm, "development")
        run("calculator_results", "ordinary", "--arm", arm)
        for script in ("score", "content"):
            run(script, arm, "development", "--protocol", "thinking-calculator")
        run(
            "compare",
            arm,
            "development",
            "--protocol",
            "thinking-calculator",
            "--control",
            "base",
        )
    from scripts.generalist_report_context import FOLDER as CONTEXT

    if not (CONTEXT / (arm + ".json")).exists():
        run("evaluate", arm, "report-context")
        expanded(arm)


def campaign(arm):
    if arm == "controls":
        run, _ = runner(arm)
        for name in ("base", PARENT):
            delivered(name, run)
        return
    available = primary()
    if len(available) == len(ARMS):
        from scripts.generalist_operand_primary import report

        report()
        supplements()
    secondary(arm)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=("controls", *ARMS))
    cli.add_argument(
        "--secondary",
        action="store_true",
        help="Resume the short and expanded panels after primary adjudication.",
    )
    args = cli.parse_args()
    if args.secondary:
        if args.arm not in ARMS or not (FOLDER / "primary.json").exists():
            cli.error("Secondary resume requires an adjudicated primary comparison")
        secondary(args.arm)
    else:
        campaign(args.arm)
