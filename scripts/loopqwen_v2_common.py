"""Local paths and bounded native execution for the independent v2 lineage."""

from pathlib import Path

from loopqwen.io import digest
from loopqwen.middle_depth import MiddleAssistant
from loopqwen.v2 import PARENT
from scripts.middle_depth_budget import worker

REPORT = Path("docs/measurements/loopqwen-v2")
MODELS = Path("exports/standalone-middle-576")
RUN = Path("checkpoints/loopqwen-v2")
SPEC = Path("research/diagnostics/loopqwen-v2/registration.md")
LIMITS = dict(profile=7200, fit=28800, dev=14400, confirm=28800, verify=7200)
SEED = 8129


def charged(stage, job):
    return worker(stage, job, root=REPORT, budgets=LIMITS)


def parent():
    path = MODELS / "loop"
    if digest(path / "adapters.safetensors") != PARENT:
        raise ValueError("Expected published update 576")
    return MiddleAssistant(path, path)
