"""Run both ordinary-anchor releases at long allowance and on the installed audio handoff."""

import argparse
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_anchor_data import ACTORS, FOLDER, PIN
from scripts.generalist_audio_work_order import FOLDER as AUDIO
from scripts.generalist_calculator_results import PARENT
from scripts.generalist_campaign import commands
from scripts.generalist_material import DATA, OUT, ROOT

DESIGN = ROOT / "anchor-transfer.md"
ENROLL = ROOT / "anchor-transfer.json"
LIMIT = ("ordinary-anchor-transfer", 430)


def identity():
    return {
        "actors": ACTORS,
        "design": digest(DESIGN),
        "training": digest(PIN),
        "audio": digest(AUDIO / "enrollment.json"),
        "install": digest(AUDIO / "install.json"),
        "development": digest(DATA / "development.json"),
    }


def verify():
    current = identity()
    current["actors"] = list(current["actors"])
    if read(ENROLL) != current:
        raise ValueError("Continuation transfer inputs differ from enrollment")


def campaign():
    verify()
    run, grade = commands(
        Path("outputs/generalist-anchor/transfer"), FOLDER / "transfer-commands.json"
    )
    for arm in ACTORS:
        run("audio_work_order", arm)
        grade(arm, "thinking-long")
        for comparator in ("base", PARENT):
            run(
                "compare",
                arm,
                "development",
                "--protocol",
                "thinking-long",
                "--control",
                comparator,
            )
    run(
        "compare",
        ACTORS[1],
        "development",
        "--protocol",
        "thinking-long",
        "--control",
        ACTORS[0],
    )
    analyses = OUT / "comparison/development/thinking-long"
    actors = {}
    for arm in ("base", PARENT, "calculator-program-12031-2048-q8", *ACTORS):
        audio = read(AUDIO / (arm + ".json"))
        actors[arm] = {
            "audio_correct": sum(r["correct"] for r in audio["replies"]),
            "audio_complete": audio["complete"],
            "audio_replies": [r["reply"]["answer"] for r in audio["replies"]],
            "audio_seconds": sum(row["seconds"] for row in audio["commands"]),
        }
        report = analyses / (arm + ".json")
        if report.is_file():
            actors[arm]["long_vs_base"] = {
                k: read(report)[k] for k in ("primary", "screen", "service")
            }
    save(
        FOLDER / "transfer.json",
        {
            "enrollment": digest(ENROLL),
            "actors": actors,
            "matched": read(analyses / (ACTORS[1] + "-vs-" + ACTORS[0] + ".json")),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("enroll", "run"))
    if parser.parse_args().phase == "enroll":
        save(ENROLL, identity())
    else:
        campaign()
