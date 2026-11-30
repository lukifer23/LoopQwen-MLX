"""M1: build the frozen v3 corpus and the frozen-Base feature cache.

Generation is CPU side and deterministic. The only GPU work here is the frozen
Base prefill that fills the evidence cache, plus a short throughput profile used to
commit the fit schedule *before* any development score is read.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx

from loopqwen.io import save
from loopqwen.v3 import corpus, features, fit
from loopqwen.v3 import module as v3module
from scripts.loopqwen_v3_common import REPORT, RUN, charged

OUT = REPORT / "build"
CORPUS = RUN / "corpus"
FEATURES = RUN / "features"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-family", type=int, default=2000)
    parser.add_argument("--dev-per-family", type=int, default=240)
    parser.add_argument("--locked-per-family", type=int, default=300)
    parser.add_argument("--skip-features", action="store_true")
    parser.add_argument("--out", default=str(OUT / "result.json"))
    args = parser.parse_args()

    receipt = {"stage": "M1"}
    with charged("profile", "v3/build") as guard:
        started = time.monotonic()
        body = corpus.build(
            per_family=args.per_family,
            dev_per_family=args.dev_per_family,
            locked_per_family=args.locked_per_family,
        )
        manuscript = corpus.write(body, CORPUS)
        receipt["corpus"] = {
            "seconds": round(time.monotonic() - started, 3),
            "directory": str(CORPUS),
            "manuscript": manuscript,
        }
        if manuscript["train_groups_overlapping_eval"] != 0:
            raise RuntimeError(
                "training pool leaks "
                f"{manuscript['train_groups_overlapping_eval']} structural groups"
            )

        frozen = features.Frozen()
        receipt["base"] = features.network_identity(frozen)

        if not args.skip_features:
            train = body["train"]
            writer = features.Writer(FEATURES, hidden=frozen.hidden_size)
            extract = time.monotonic()
            positions = 0
            for index, row in enumerate(train):
                prompt_ids, answer_ids = frozen.encode(row["prompt"], row["answer"])
                if frozen.tokenizer.encode(row["prompt"] + row["answer"])[: len(prompt_ids)] != prompt_ids:
                    raise RuntimeError("token boundary is not a prefix at " + row["id"])
                evidence, target = frozen.example(prompt_ids, answer_ids)
                writer.add(
                    row["id"], evidence, target, answer_ids,
                    meta={
                        "family": row["family"],
                        "steps": row["transitions"],
                        "cohort": row["cohort"],
                        "prompt_tokens": len(prompt_ids),
                        "last_prompt_id": int(prompt_ids[-1]),
                    },
                )
                positions += len(prompt_ids) + len(answer_ids)
                if index % 500 == 0:
                    guard()
            writer.close()
            mx.synchronize()
            receipt["features"] = {
                "items": len(train),
                "positions": positions,
                "seconds": round(time.monotonic() - extract, 3),
                "directory": str(FEATURES),
                "evidence_positions": writer.ev_positions,
                "target_positions": writer.tgt_positions,
                "bytes": sum(
                    (FEATURES / n).stat().st_size
                    for n in ("evidence.npy", "targets.npy")
                ),
            }

            # ------------------------------------------------ throughput profile
            cache = features.Cache(FEATURES)
            items = {row["id"]: row for row in train}
            engine = fit.Engine(frozen, cache)
            engine.prepare_preservation()
            curriculum = fit.Curriculum(cache, items, seed=3101, batch_size=4)
            profile = {}
            for family in ("routing", "ledger"):
                for steps in (1, 2, 3):
                    cursor = next(
                        i for i in range(len(curriculum.order) * 400)
                        if curriculum.order[i % len(curriculum.order)] == (family, steps)
                    )
                    batches = [curriculum.at(cursor + i * len(curriculum.order))
                               for i in range(3)]
                    for batch in batches:
                        engine.train_step(batch)
                    mx.synchronize()
                    clock = time.monotonic()
                    for _ in range(8):
                        engine.train_step(batches[0])
                    mx.synchronize()
                    span = time.monotonic() - clock
                    profile[f"{family}/K{steps}"] = {
                        "steps_per_second": round(8 / span, 3),
                        "batch_positions": batches[0].positions(),
                        "positions_per_second": round(
                            8 * batches[0].positions() / span, 1
                        ),
                    }
            receipt["module_parameters"] = v3module.size_of(
                engine.module.trainable_parameters()
            )
            receipt["profile"] = {
                "runs": profile,
                "peak_memory_gib": round(mx.get_peak_memory() / 2**30, 3),
                "curriculum": curriculum.describe(),
            }
            # Commit the schedule from this measurement only.
            slowest = min(row["positions_per_second"] for row in profile.values())
            receipt["schedule"] = {
                "positions_per_second_floor": slowest,
                "seconds_for_250k": round(250_000 / slowest, 1),
                "plan": [25_000, 100_000, 250_000],
                "note": "milestones committed before any development score",
            }
        receipt["resources"] = guard_snapshot()
        receipt["elapsed_seconds"] = round(time.monotonic() - started, 2)
        save(Path(args.out), receipt)
        print(json.dumps({
            "cohorts": {k: v["items"] for k, v in manuscript["cohorts"].items()},
            "overlap": manuscript["train_groups_overlapping_eval"],
            "features": receipt.get("features", {}).get("seconds"),
            "profile": receipt.get("profile", {}).get("runs"),
            "schedule": receipt.get("schedule"),
            "params": receipt.get("module_parameters"),
        }, indent=2))
        return 0


def guard_snapshot():
    from loopqwen.worker import resources

    body = resources()
    body.pop("processes", None)
    return body


if __name__ == "__main__":
    raise SystemExit(main())
