"""Run the original phase-7 exact-optimizer test with the registered historical code."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile

from loopqwen.io import save
from scripts.procedure_layout import OUT

REVISION = "0fda5c2156791cf5de8064f7ca8555311922d4d3"
TEST = "tests/test_phase7.py::test_exact_parent_and_resumed_cursor"


def run():
    repo = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        checkout = Path(tmp)
        with subprocess.Popen(
            [
                "git",
                "archive",
                REVISION,
                "loopqwen",
                "tests",
                "experiments",
                "configs",
                "docs/measurements/phase5",
                "docs/measurements/phase6",
                "pyproject.toml",
            ],
            cwd=repo,
            stdout=subprocess.PIPE,
        ) as archive:
            subprocess.run(
                ["tar", "-xf", "-", "-C", checkout], stdin=archive.stdout, check=True
            )
            if archive.wait():
                raise ValueError("historical git archive failed")
        for directory in ("data", "checkpoints"):
            (checkout / directory).symlink_to(
                repo / directory, target_is_directory=True
            )
        check = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", TEST],
            cwd=checkout,
            env=dict(os.environ, PYTHONPATH=str(checkout), HF_HUB_OFFLINE="1"),
            capture_output=True,
            text=True,
        )
        if check.returncode or "1 passed" not in check.stdout:
            raise RuntimeError(check.stdout + check.stderr)
        save(
            repo / OUT / "historical-recovery.json",
            dict(revision=REVISION, test=TEST, output=check.stdout),
        )
        print(check.stdout)


if __name__ == "__main__":
    run()
