"""Test the frozen preference model's response to computation and supplied evidence."""

from pathlib import Path

from loopqwen.io import digest, read
from scripts.generalist_campaign import commands
from scripts.generalist_evaluate import serving_arm
from scripts.generalist_material import OUT


def run_controls():
    selection = read(OUT / "selection/12031.json")
    candidate = selection["selected"]
    release, _ = serving_arm(candidate)
    if digest(release) != selection["winner"]["weights"]:
        raise ValueError("Frozen weights changed")
    run, grade = commands(
        Path("outputs/generalist-decision-controls"),
        OUT / "campaign/decision-controls.json",
    )
    protocol = "thinking-reserve"
    failed = []
    # The selected complete recipe passes through this intermediate release.
    # Both final horizons were frozen before observing either intermediate score.
    intermediate = "seed-28019-3072-q8"
    run("recovery", "seed-28019-3072")
    run("replication_audit", "--supervised-examples", 3072)
    try:
        grade(intermediate)
        run("compare", intermediate, "development")
        run("compare", intermediate, "development", "--control", "seed-12031-3072-q8")
        run("retention", intermediate)
    except RuntimeError as exc:
        failed.append(str(exc))
    reserved_grades = []
    for arm in (candidate, "base"):
        try:
            grade(arm, protocol)
            run(
                "compare",
                arm,
                "development",
                "--protocol",
                protocol,
                "--control",
                arm,
                "--control-protocol",
                "thinking",
            )
            reserved_grades.append(arm)
            run("answer_reserve", arm)
        except RuntimeError as exc:
            failed.append(str(exc))
    if len(reserved_grades) == 2:
        run("compare", candidate, "development", "--protocol", protocol)
    for arm in (candidate, "base"):
        try:
            if arm != "base":
                run("evaluate", arm, "finance-interventions")
            run("finance", arm)
            run("evaluate", arm, "finance-interventions", "--protocol", protocol)
            run("finance", arm, "--protocol", protocol)
        except RuntimeError as exc:
            failed.append(str(exc))
    try:
        single = candidate + "-once"
        grade(single)
        run("compare", candidate, "development", "--control", single)
    except RuntimeError as exc:
        failed.append(str(exc))
    if failed:
        raise RuntimeError(failed)


if __name__ == "__main__":
    run_controls()
