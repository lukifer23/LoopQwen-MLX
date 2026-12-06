"""Rebuild the schedules, training labels and independent calendar in a fresh offline checkout."""

import subprocess
import time
from pathlib import Path

from loopqwen.io import digest, save
from scripts.generalist_calendar_handoff import PIN as CALENDAR
from scripts.generalist_calendar_handoff import PUBLIC, WORLDS
from scripts.generalist_decision_teacher import schedule as mixed
from scripts.generalist_operand_data import (
    CALC,
    DATA,
    FILING,
    FOLDER,
    PIN,
    POOL,
    PUBLISHER,
    ROOT,
    SCHOOL,
    SOURCE,
    TRAIN,
)
from scripts.generalist_operand_probe import PIN as PROBE
from scripts.generalist_operand_probe import PUBLIC as PROBE_LABELS
from scripts.generalist_rehearsal_rebuild import scoring_tree


def main():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    files = (
        POOL,
        PUBLISHER,
        CALC,
        FILING,
        mixed(48109),
        DATA / "development.json",
        PUBLISHER.with_name("gsm-test-official.jsonl"),
    )
    archive = (
        Path("scripts"),
        Path("loopqwen"),
        Path("experiments"),
        Path("research/experiments"),
        ROOT,
        SOURCE,
    )
    begin = time.monotonic()
    with scoring_tree(commit, archive, files) as (clean, run):
        run("school_programs")
        run("operand_data")
        run("calendar_handoff", "build")
        run("operand_probe", "build")
        outputs = (SCHOOL, TRAIN, PIN, WORLDS, PUBLIC, CALENDAR, PROBE, PROBE_LABELS)
        for p in outputs:
            if digest(clean / p) != digest(p):
                raise ValueError(f"Nonreproducible inputs: {p}")
    save(
        FOLDER / "clean-inputs.json",
        {
            "commit": commit,
            "supplied": {str(p): digest(p) for p in files},
            "rebuilt": {str(p): digest(p) for p in outputs},
            "seconds": time.monotonic() - begin,
            "scope": "Fresh git archive and offline tokenizer. Recreated all 1,536 token rows from the named upstream pools, both order identities, all public operand labels, the calendar with two executable implementations, and the independent diagnostic labels.",
        },
    )


if __name__ == "__main__":
    main()
