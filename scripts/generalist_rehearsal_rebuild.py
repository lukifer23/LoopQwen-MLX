"""Recompute the portfolio from archived native token batches in a fresh source checkout."""

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_anchor_campaign import PROGRAM, PROTOCOL
from scripts.generalist_anchor_data import ACTORS, FOLDER
from scripts.generalist_calculator_data import PANEL, REQUESTS
from scripts.generalist_calculator_results import FOLDER as EXHIBITS
from scripts.generalist_calculator_results import PARENT
from scripts.generalist_calculator_transfer import PUBLIC, TRANSFER
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_rehearsal_repeat import ARM


def main():
    models = ("base", PARENT, PROGRAM, *ACTORS, ARM)
    sources = (DATA / "development.json", REQUESTS, PANEL, PUBLIC)
    reports = read(FOLDER / "workload.json")["arms"]
    repo = Path.cwd()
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
        for split in ("development", "calculator-exhibits", "calculator-tatqa"):
            inputs.append(OUT / "generation" / split / "thinking/batch-8" / arm)
    checks = {}
    started = time.monotonic()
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
            dest.write_bytes(path.read_bytes())
        benchmark = Path("data/standard-five/env")
        (clean / benchmark).parent.mkdir(parents=True, exist_ok=True)
        (clean / benchmark).symlink_to(repo / benchmark, target_is_directory=True)
        environment = dict(os.environ, PYTHONPATH=str(clean), HF_HUB_OFFLINE="1")

        def run(script, *args):
            subprocess.run(
                [sys.executable, "-m", "scripts.generalist_" + script, *args],
                cwd=clean,
                env=environment,
                check=True,
                stdout=subprocess.DEVNULL,
            )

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
            for phase, corpus in (
                ("exhibits", "exhibits"),
                ("transfer", "calculator-tatqa"),
            ):
                run("calculator_results", phase, "--arm", arm)
                path = EXHIBITS / corpus / (arm + ".json")
                actual, expected = read(clean / path), read(path)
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
            if result != reports[arm]["correct"]:
                raise ValueError("Different published portfolio counts")
            checks[arm] = result
    save(
        FOLDER / "clean-workload.json",
        {
            "commit": commit,
            "answers": 688 * len(models),
            "jobs": 340 * len(models),
            "seconds": time.monotonic() - started,
            "checked": checks,
            "supplied": {str(p): digest(p) for p in sources},
            "executable_reference": digest(TRANSFER),
            "scope": "Fresh git archive with frozen native batches and no previous model scores. Supplied four frozen data files and the installed IFEval scorer. Recomputed every exact ordinary answer and both four-answer publisher group scores. All measured publisher native costs reproduced. CPU delivery was timed anew.",
        },
    )


if __name__ == "__main__":
    main()
