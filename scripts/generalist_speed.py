"""Replay identical real continuation tokens to measure native per-token service costs."""

import argparse
import time

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_lm.models.cache import make_prompt_cache

from loopqwen.episodic import project
from loopqwen.generalist import load_native
from loopqwen.io import digest, read, save
from scripts.generalist_evaluate import serving_arm
from scripts.generalist_fit import BUDGET
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.middle_depth_budget import worker


def benchmark(arm):
    data = DATA / "retention.json"
    if digest(data) != read(ROOT / "retention.json")["sha256"]:
        raise ValueError(data)
    rows = [r for r in read(data) if r["family"] in {"books", "documentation"}]
    # Each block of eight alternates independent books and documentation chapters.
    chosen = []
    for family in ("books", "documentation"):
        seen = set()
        for r in rows:
            if r["family"] == family and r["group"] not in seen:
                chosen.append(r)
                seen.add(r["group"])
            if len(seen) == 8:
                break
    if len(chosen) != 16 or any(
        len(r["p"]) != 96 or len(r["answers"][0]) != 64 for r in chosen
    ):
        raise ValueError("unequal fixed-shape benchmark")
    chosen = [v for pair in zip(chosen[:8], chosen[8:], strict=True) for v in pair]
    with worker("eval", "service-fixed-" + arm, root=OUT, budgets=BUDGET) as guard:
        start = time.monotonic()
        release, bits = serving_arm(arm)
        model, _ = load_native(
            candidate=release is not None, weights=release, bits=bits
        )
        mx.synchronize()
        loaded = time.monotonic() - start
        head = model.text if release else model
        hidden = model.hidden if release else model.model
        records = []
        for width in [1, 8]:
            for offset in range(0, len(chosen), width):
                rs = chosen[offset : offset + width]
                p = mx.array([r["p"] for r in rs])
                a = mx.array([r["answers"][0] for r in rs])
                cache = make_prompt_cache(model)
                mx.eval(p, a)
                mx.synchronize()
                begin = time.monotonic()
                last = project(head, hidden(p, cache=cache)[:, -1])
                mx.eval(last)
                prefill = time.monotonic() - begin
                gold_nll = []
                start_decode = time.monotonic()
                for i in range(63):
                    gold_nll.append(
                        nn.losses.cross_entropy(last.astype(mx.float32), a[:, i])
                    )
                    last = model(a[:, i : i + 1], cache=cache)[:, -1]
                    mx.eval(last)
                mx.synchronize()
                decode = time.monotonic() - start_decode
                gold_nll.append(
                    nn.losses.cross_entropy(last.astype(mx.float32), a[:, 63])
                )
                loss = float(mx.stack(gold_nll).mean())
                records.append(
                    {
                        "width": width,
                        "ids": [r["id"] for r in rs],
                        "prefill": prefill,
                        "decode": decode,
                        "nll": loss,
                        "cold_for_width": offset == 0,
                    }
                )
                guard()
        summary = {}
        for w in (1, 8):
            xs = [r for r in records if r["width"] == w]
            sec = sum(r["decode"] for r in xs)
            summary[w] = {
                "batches": len(xs),
                "decode_tokens_per_second": 63 * w * len(xs) / sec,
                "prefill_median_seconds": float(np.median([r["prefill"] for r in xs])),
                "batch_decode_median_seconds": float(
                    np.median([r["decode"] for r in xs])
                ),
                "batch_decode_p95_seconds": float(
                    np.quantile([r["decode"] for r in xs], 0.95)
                ),
            }
        save(
            OUT / "fixed-service" / (arm + ".json"),
            {
                "load": loaded,
                "precision": bits or 16,
                "weights": digest(release)
                if release
                else "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
                "summary": summary,
                "records": records,
                "definition": "Controlled replay. Sixteen distinct 96-token contexts followed by 63 cached one-token calls producing 64 target predictions. One host synchronization per call. The answers and number of calls are identical across arms. Timing excludes final loss aggregation; report free generation separately.",
            },
        )
        print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    benchmark(p.parse_args().arm)
