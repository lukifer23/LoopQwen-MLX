"""Execute the held-out calendar and forced operand readouts under their own subcaps."""

import argparse
from pathlib import Path

from loopqwen.io import read
from scripts.generalist_calendar_handoff import DEST, READERS, SPLIT
from scripts.generalist_campaign import commands
from scripts.generalist_operand_data import FOLDER
from scripts.generalist_operand_probe import PROBE
from scripts.generalist_operand_probe import READERS as PROBED


def run_stage(stage):
    run, _ = commands(
        Path("outputs/generalist-operand") / stage, FOLDER / (stage + "-commands.json")
    )
    disposition = FOLDER / "early-supplements.json"
    attempts = read(disposition) if disposition.exists() else {}
    if stage == "calendar":
        for arm in READERS:
            if (DEST / (arm + ".json")).exists() or ("calendar/" + arm) in attempts:
                continue
            run("evaluate", arm, SPLIT)
            run("calendar_handoff", arm)
    else:
        for arm in PROBED:
            if (PROBE / (arm + ".json")).exists() or ("probe/" + arm) in attempts:
                continue
            run("operand_probe", arm)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("calendar", "probe"))
    run_stage(cli.parse_args().stage)
