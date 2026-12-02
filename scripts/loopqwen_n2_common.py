"""Lineage n2 (twin and cost test for the carried native state): own tree and charge ledger."""

from pathlib import Path

from scripts.middle_depth_budget import worker

REPORT = Path("docs/measurements/loopqwen-n2")
RUN = Path("checkpoints/loopqwen-n2")
LIMITS = {"measure": 7_200, "train": 16_200}


def charged(stage, job):
    return worker(stage, job, root=REPORT, budgets=LIMITS)
