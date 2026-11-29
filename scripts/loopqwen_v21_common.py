"""Local paths and bounded native execution for the v2.1 lineage."""

from pathlib import Path

from scripts.middle_depth_budget import worker

REPORT = Path("docs/measurements/loopqwen-v21")
MODELS = Path("exports/standalone-middle-576")
RUN = Path("checkpoints/loopqwen-v21")
EXPORTS = Path("exports/loopqwen-v21")
SPEC = Path("research/diagnostics/loopqwen-v21/registration.md")
LIMITS = {
    "profile": 7200,
    "mechanism": 18000,
    "broad": 21600,
    "eval": 32400,
    "verify": 7200,
    "memory": 10800,
    "curriculum": 10800,
    "selector": 7200,
}
SEED = 2141


def charged(stage, job):
    return worker(stage, job, root=REPORT, budgets=LIMITS)


def base_text():
    from loopqwen.ordinary_model import ordinary

    model, tokenizer, _ = ordinary(MODELS / "base", require_release=True)
    return model.text, tokenizer
