"""Lineage n1 (native recurrent state): own measurement tree and charge ledger."""

from pathlib import Path

from scripts.middle_depth_budget import worker

REPORT = Path("docs/measurements/loopqwen-n1")
RUN = Path("checkpoints/loopqwen-n1")
LIMITS = {"measure": 21_600, "train": 21_600}


def charged(stage, job):
    return worker(stage, job, root=REPORT, budgets=LIMITS)
