"""Run the frozen service and installed work order for one preserved reader."""

import argparse
from pathlib import Path

from scripts.generalist_campaign import commands
from scripts.generalist_decision_teacher import FOLDER, SEEDS
from scripts.generalist_filing_campaign import grade_service


def evaluate(seed):
    arm = f"preserved-{seed}-512-q8"
    tag = arm.removesuffix("-q8")
    run, grade = commands(
        Path("outputs/generalist-decision") / str(seed),
        FOLDER / f"commands-{seed}.json",
    )
    run("recovery", tag)
    run("lineage_storage", tag)
    run("retention", arm)
    run("retention_effects", arm, "base")
    grade_service(arm, run, grade)
    grade(arm, "thinking-long")
    for control in ("base", f"nonfiction-mixed-{seed}-512-q8"):
        run(
            "compare",
            arm,
            "development",
            "--protocol",
            "thinking-long",
            "--control",
            control,
        )
    run("audio_work_order", arm)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("seed", type=int, choices=SEEDS)
    evaluate(cli.parse_args().seed)
