"""Run the same native service and long-budget delivery scorer for the four fitted readers."""

import argparse
from pathlib import Path

from scripts.generalist_campaign import commands
from scripts.generalist_filing_campaign import grade_service
from scripts.generalist_operand_data import ARMS, FOLDER, SOURCE

LONG = "thinking-long-calculator"
PARENT = SOURCE.stem + "-q8"


def delivered(arm, run):
    run("calculator_results", "ordinary-long", "--arm", arm)
    for scorer in ("score", "content"):
        run(scorer, arm, "development", "--protocol", LONG)


def campaign(arm):
    run, grade = commands(
        Path("outputs/generalist-operand") / arm, FOLDER / (arm + "-commands.json")
    )
    if arm == "controls":
        for name in ("base", PARENT):
            delivered(name, run)
        return
    tag = arm.removesuffix("-q8")
    run("recovery", tag)
    run("lineage_storage", tag)
    run("retention", arm)
    run("retention_effects", arm, "base")
    grade_service(arm, run, grade)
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
        run("compare", arm, "development", "--protocol", LONG, "--control", control)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=("controls", *ARMS))
    campaign(cli.parse_args().arm)
