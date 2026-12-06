"""Recompute the portfolio from archived native token batches in a fresh source checkout."""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from loopqwen.io import digest, read, save
from loopqwen.store import clone_or_copy
from scripts.generalist_anchor_campaign import PROGRAM, PROTOCOL
from scripts.generalist_anchor_data import ACTORS, FOLDER
from scripts.generalist_calculator_data import PANEL, REQUESTS
from scripts.generalist_calculator_results import FOLDER as EXHIBITS
from scripts.generalist_calculator_results import PARENT
from scripts.generalist_calculator_transfer import PUBLIC, TRANSFER
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_rehearsal_repeat import ARM


@contextmanager
def scoring_tree(commit, inputs, sources, *, ifeval=False):
    with tempfile.TemporaryDirectory() as d:
        clean = Path(d)
        with tempfile.TemporaryFile() as archive:
            subprocess.run(
                ["git", "archive", commit, "--", *map(str, inputs)],
                stdout=archive,
                check=True,
            )
            archive.seek(0)
            subprocess.run(["tar", "-xf", "-", "-C", clean], stdin=archive, check=True)
        for path in sources:
            dest = clean / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            clone_or_copy(path, dest)
        if ifeval:
            benchmark = Path("data/standard-five/env")
            (clean / benchmark).parent.mkdir(parents=True, exist_ok=True)
            (clean / benchmark).symlink_to(
                Path.cwd() / benchmark, target_is_directory=True
            )
        environment = dict(os.environ, PYTHONPATH=str(clean), HF_HUB_OFFLINE="1")

        def run(script, *args):
            subprocess.run(
                [sys.executable, "-m", "scripts.generalist_" + script, *args],
                cwd=clean,
                env=environment,
                check=True,
                stdout=subprocess.DEVNULL,
            )

        yield clean, run


def publisher_outcomes(checkout, run, arm):
    result = {}
    for phase, corpus in (
        ("exhibits", "exhibits"),
        ("transfer", "calculator-tatqa"),
    ):
        run("calculator_results", phase, "--arm", arm)
        path = EXHIBITS / corpus / (arm + ".json")
        actual, expected = read(checkout / path), read(path)
        for record in (actual, expected):
            del (
                record["cpu_delivery_seconds"],
                record["service_plus_delivery_seconds"],
            )
        if actual != expected:
            raise ValueError(
                "Different executable outcomes or native cost for " + arm
            )
        result[corpus] = sum(actual["complete"].values())
    return result


def main(filings=False, repair=False, technical=False, decisions=False, operands=False):
    expanded = filings or repair or technical or decisions or operands
    models = ("base", PARENT, PROGRAM, *ACTORS, ARM)
    sources = (DATA / "development.json", REQUESTS, PANEL, PUBLIC)
    output = FOLDER
    splits = ("development", "calculator-exhibits", "calculator-tatqa")
    if expanded:
        from scripts.generalist_filing_campaign import ARMS, CONTEXT
        from scripts.generalist_filing_campaign import FOLDER as FILINGS
        from scripts.generalist_report_context import PUBLIC as EXPANDED

        models = ("base", ACTORS[0], *ARMS)
        sources += (EXPANDED,)
        splits += ("report-context",)
        output = FILINGS
        if operands:
            from scripts.generalist_operand_data import ARMS as OPERAND_ARMS
            from scripts.generalist_operand_data import FOLDER as OPERAND_RESULTS

            output = OPERAND_RESULTS
            model_results = read(output / "result.json")["arms"]
            models = [a for a in OPERAND_ARMS if model_results[a]["workload"] is not None and model_results[a]["expanded"] is not None]
            reports = {k: v["workload"] for k, v in read(output / "result.json")["arms"].items()}
        elif decisions:
            from scripts.generalist_decision_teacher import ARMS as PRESERVED
            from scripts.generalist_decision_teacher import FOLDER as DECISIONS

            output = DECISIONS
            models = PRESERVED
            reports = {k: v["workload"] for k, v in read(output / "result.json")["arms"].items()}
        elif technical:
            from scripts.generalist_technical_rehearsal import ARMS as NEW_ARMS
            from scripts.generalist_technical_rehearsal import BOOK
            from scripts.generalist_technical_rehearsal import (
                FOLDER as TECHNICAL_RESULTS,
            )

            output = TECHNICAL_RESULTS
            models = (BOOK, *NEW_ARMS.values())
            reports = {
                k: v["workload"]
                for k, v in read(output / "result.json")["arms"].items()
            }
        elif repair:
            from scripts.generalist_prose_repair import ARM as REPAIRED
            from scripts.generalist_prose_repair import FOLDER as REPAIR_RESULTS

            models = (REPAIRED,)
            output = REPAIR_RESULTS
            reports = {REPAIRED: read(output / "result.json")["workload"]}
        else:
            reports = {
                k: v["workload"]
                for k, v in read(output / "result.json")["arms"].items()
            }
    else:
        reports = read(FOLDER / "workload.json")["arms"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    inputs = [
        Path("loopqwen"),
        Path("scripts"),
        Path("experiments"),
        Path("research/experiments"),
        ROOT,
        EXHIBITS / "qualification.json",
        TRANSFER,
    ]
    for arm in models:
        for split in splits:
            inputs.append(OUT / "generation" / split / "thinking/batch-8" / arm)
    checks = {}
    started = time.monotonic()
    with scoring_tree(commit, inputs, sources, ifeval=True) as (clean, run):
        for arm in models:
            run("calculator_results", "ordinary", "--arm", arm)
            run("score", arm, "development", "--protocol", PROTOCOL)
            score = OUT / "scores/development" / PROTOCOL / "batch-8" / (arm + ".json")
            actual, expected = read(clean / score), read(score)
            for k in ("rows", "families", "macro", "tokens"):
                if actual[k] != expected[k]:
                    raise ValueError(f"Different ordinary {k} for {arm}")
            n = sum(r["primary"] for r in actual["rows"])
            result = {"ordinary": n}
            result.update(publisher_outcomes(clean, run, arm))
            if result != reports[arm]["correct"]:
                raise ValueError("Different published portfolio counts")
            if expanded:
                run("report_context", arm)
                path = CONTEXT / (arm + ".json")
                actual, expected = read(clean / path), read(path)
                for record in (actual, expected):
                    del record["cost"]["cpu_delivery_seconds"]
                if actual != expected:
                    raise ValueError(
                        "Different full-filing replies or timings for " + arm
                    )
                result["expanded"] = sum(actual["complete"].values())
            checks[arm] = result
    save(
        output / "clean-workload.json",
        {
            "commit": commit,
            "answers": (976 if expanded else 688) * len(models),
            "jobs": (436 if expanded else 340) * len(models),
            "seconds": time.monotonic() - started,
            "checked": checks,
            "supplied": {str(p): digest(p) for p in sources},
            "executable_reference": digest(TRANSFER),
            "scope": "Fresh git archive with frozen native batches and no previous model scores. Supplied the named input files and installed IFEval scorer. Recomputed each ordinary and publisher decision, plus the expanded evidence intervention when enrolled. Publisher native costs reproduced. CPU delivery was timed anew.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--filings", action="store_true")
    selection.add_argument("--repair", action="store_true")
    selection.add_argument("--technical", action="store_true")
    selection.add_argument("--decisions", action="store_true")
    selection.add_argument("--operands", action="store_true")
    main(**vars(parser.parse_args()))
