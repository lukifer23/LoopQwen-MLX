"""Local paths, certified identities and bounded native execution for v3.

The v3 lineage is separate from v2.1: its own store, its own registration, its own
measurement tree. Historical code, pins and replay paths are read-only inputs here.
"""

from __future__ import annotations

from pathlib import Path

from scripts.middle_depth_budget import worker

ROOT = Path(__file__).resolve().parents[1]
REPORT = Path("docs/measurements/loopqwen-v3")
RUN = Path("checkpoints/loopqwen-v3")
EXPORTS = Path("exports/loopqwen-v3")
SPEC = Path("research/diagnostics/loopqwen-v3/registration.md")
STATE = Path("research/diagnostics/loopqwen-v3/state.json")
SOURCES = Path("research/sources/loopqwen-v3")
STORE_CONFIG = Path("research/diagnostics/loopqwen-v3/store.json")
HISTORICAL_STORE = Path("~/Library/Application Support/LoopQwen/store-v21").expanduser()
STORE_ROOT = Path("~/Library/Application Support/LoopQwen/store-v3").expanduser()
MODELS = Path("exports/standalone-middle-576")
BASE = MODELS / "base"

# Charged native worker-seconds. The mechanism stage is two hours including
# qualification and evaluation; RSI and the product screen are each unlocked by
# the gate above them and carry their own two hours.
LIMITS = {
    "profile": 900,
    "mechanism": 7200,
    "rsi": 7200,
    "product": 7200,
    "verify": 1800,
    "restore": 900,
}
SEED = 3101
DECISION_SEED = 31027


def charged(stage, job):
    return worker(stage, job, root=REPORT, budgets=LIMITS)


def base_text():
    """The pinned, certified BF16 Base text model. Frozen everywhere in v3."""
    from loopqwen.ordinary_model import ordinary

    model, tokenizer, _ = ordinary(BASE, require_release=True)
    return model.text, tokenizer


def base_identity():
    from loopqwen.io import digest
    from loopqwen.ordinary_model import CERTIFIED_INVENTORY

    return {
        "release": str(BASE),
        "inventory": CERTIFIED_INVENTORY,
        "inventory_digest": digest(BASE / "tool-export-files.json"),
        "provenance_digest": digest(BASE / "provenance.json"),
    }
