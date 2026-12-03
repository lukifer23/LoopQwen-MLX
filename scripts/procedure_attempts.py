"""Fresh R1 disagreement mining, with independently verified routes and stored decodes."""

import argparse
import hashlib
from pathlib import Path
import mlx.core as mx
from mlx_lm.sample_utils import make_sampler
from loopqwen.io import read, save, digest
from loopqwen.v3 import features, diagset
from scripts.loopqwen_n1 import exemplars
from scripts.middle_depth_budget import worker
from scripts.routing_successor import decode, install
from scripts.routing_successor_data import generate, rows, score
from scripts.procedure_routing import OUT

ROOT = Path("research/diagnostics/procedure")
BUDGET = {"procedure": read(ROOT / "pilot.json")["native_worker_seconds_max"]}


def cohort():
    banned, _ = diagset.prior_groups_and_effective()
    for name in ("development", "primary", "wording", "unseen", "training", "relabel"):
        banned.update(r["group"] for r in rows(name))
    for tag in ("mining", "routing-dev"):
        cases = [
            r for d in (2, 3, 4) for r in generate("procedure-" + tag, d, 8, banned)
        ]
        save(ROOT / (tag + ".json"), cases)


def run(arm):
    with worker("procedure", "routes-" + arm, root=OUT, budgets=BUDGET) as guard:
        f = features.Frozen()
        text, tok = f.text, f.tokenizer
        if arm != "base":
            install(text)
            path = Path("adapters/routing-successor") / (arm + ".safetensors")
            assert digest(path) == read(path.parent / "release.json")[arm]["sha"]
            text.load_weights(str(path), strict=False)
        text.eval()
        for split in ("mining", "routing-dev"):
            for row in read(ROOT / (split + ".json")):
                path = OUT / split / arm / (row["id"] + ".json")
                if path.exists():
                    continue
                results = {}
                modes = {
                    "k1": ["answer", "retry", "workpad"],
                    "base": ["trace"],
                    "k2": ["answer"],
                }[arm]
                for mode in modes:
                    prompt = (
                        exemplars("trace" if mode == "trace" else "answer")
                        + row["prompt"]
                    )
                    sampler = None
                    if mode == "retry":
                        mx.random.seed(
                            int(hashlib.sha256(row["id"].encode()).hexdigest()[:8], 16)
                        )
                        sampler = make_sampler(temp=0.7)
                    if mode == "workpad":
                        prompt += "Write just the first intermediate station, then the FINAL line.\n"
                    pred = decode(
                        text,
                        tok,
                        prompt,
                        2 if arm == "k2" else 1,
                        "trace" if mode == "trace" else "answer",
                        guard,
                        sampler=sampler,
                    )
                    results[mode] = dict(
                        **pred,
                        **score(pred["text"], row["instance"]["nodes"], row["trace"]),
                    )
                save(path, dict(id=row["id"], group=row["group"], results=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("cohort", "base", "k1", "k2"))
    a = p.parse_args()
    cohort() if a.action == "cohort" else run(a.action)
