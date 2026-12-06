"""Regrade the primary native replies from a clean archived checkout."""

import argparse
import subprocess
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_transfer import PUBLIC as TAT_PUBLIC
from scripts.generalist_calendar_handoff import DEST, PUBLIC, READERS, SPLIT, WORLDS
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_operand_campaign import LONG, PARENT
from scripts.generalist_operand_data import FOLDER
from scripts.generalist_rehearsal_rebuild import (
    EXHIBITS,
    PANEL,
    REQUESTS,
    TRANSFER,
    publisher_outcomes,
    scoring_tree,
)


def rebuild(*, scale=False, modulation=False, precision=False):
    folder = FOLDER
    arms = (*READERS, PARENT)
    calendars = [a for a in READERS if (DEST / (a + ".json")).exists()]
    if modulation:
        from scripts.generalist_modulation_fit import ARMS
        from scripts.generalist_modulation_fit import DEST as MODULATION
        from scripts.generalist_service_precision import ARM as QUANTIZED_BASE
        from scripts.generalist_service_scale_fit import PARENT as START

        folder = MODULATION
        arms = ("base", START, *ARMS)
        if (OUT / "content/development" / LONG / (QUANTIZED_BASE + ".json")).exists():
            arms += (QUANTIZED_BASE,)
        calendars = []
    elif scale or precision:
        from scripts import generalist_service_scale_fit as study

        folder = study.FOLDER
        arms = ("base", study.PARENT, *study.ARMS)
        if precision:
            from scripts.generalist_service_precision import ARM
            from scripts.generalist_service_precision import DEST as PRECISION

            folder = PRECISION
            arms += (ARM,)
        calendars = []
    raw = OUT / "generation/development/thinking-long/batch-8"
    calendar = OUT / "generation" / SPLIT / "thinking/batch-8"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    inputs = [
        Path("loopqwen"),
        Path("scripts"),
        Path("experiments"),
        Path("research/experiments"),
        ROOT,
        EXHIBITS / "qualification.json",
        TRANSFER,
        *(
            OUT / "generation" / split / "thinking/batch-8" / a
            for a in arms
            for split in ("calculator-exhibits", "calculator-tatqa")
        ),
        *(raw / a for a in arms),
        *(calendar / a for a in calendars),
        *(OUT / "retention" / (a + ".json") for a in arms if a != "base-q8"),
    ]
    sources = [DATA / "development.json", REQUESTS, PANEL, TAT_PUBLIC]
    if calendars:
        inputs.append(WORLDS)
        sources.append(PUBLIC)
    checks = {}
    with scoring_tree(commit, inputs, sources, ifeval=True) as (checkout, run):
        for a in arms:
            checks[a + "/publishers"] = publisher_outcomes(checkout, run, a)
            if a not in ("base", "base-q8"):
                run("retention_effects", a, "base")
                p = OUT / "retention-effects" / (a + "-vs-base.json")
                if read(checkout / p) != read(p):
                    raise ValueError(p)
                checks[a + "/retention"] = digest(p)
            run("calculator_results", "ordinary-long", "--arm", a)
            for policy in ("thinking-long", LONG):
                run("score", a, "development", "--protocol", policy)
                run("content", a, "development", "--protocol", policy)
                path = OUT / "scores/development" / policy / "batch-8" / (a + ".json")
                left, right = read(checkout / path), read(path)
                for k in ("rows", "families", "macro", "tokens"):
                    if left[k] != right[k]:
                        raise ValueError((path, k))
                screened = OUT / "content/development" / policy / (a + ".json")
                if read(checkout / screened) != read(screened):
                    raise ValueError(screened)
                checks[a + "/" + policy] = {
                    "answers": len(left["rows"]),
                    "strict": sum(v["primary"] for v in left["rows"]),
                    "content": sum(
                        v["visible_content_screen"]
                        for v in read(screened)["by_family"].values()
                    ),
                }
            if a in calendars:
                run("calendar_handoff", a)
                p = DEST / (a + ".json")
                if read(checkout / p) != read(p):
                    raise ValueError(p)
                checks[a + "/" + SPLIT] = {"answers": 192, "result": digest(p)}
    save(
        folder / "clean-primary.json",
        {
            "source_commit": commit,
            "inputs": {str(p): digest(p) for p in sources},
            "outcomes": checks,
            "scope": "Recomputed visible answers, strict and content decisions, complete publisher jobs, retention effects from native measurements, and any completed calendar groups. CPU action interpretation times vary across invocations.",
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    study = cli.add_mutually_exclusive_group()
    study.add_argument("--scale", action="store_true")
    study.add_argument("--modulation", action="store_true")
    study.add_argument("--precision", action="store_true")
    rebuild(**vars(cli.parse_args()))
