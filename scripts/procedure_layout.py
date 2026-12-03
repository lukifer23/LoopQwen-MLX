"""Repository paths and enrolled native schedules shared by workers and offline scoring."""

from pathlib import Path

ROOT = Path("research/diagnostics/procedure")
OUT = Path("docs/measurements/procedure")
STORE = Path("checkpoints/procedure-p1/store")
RELEASE = Path("adapters/procedure-p1")
SCHEDULES = ((1, 1), (2, 1), (1, 2), (2, 2))
