"""Measure held-out book continuation loss and preserve unconstrained native generations."""

import argparse
import time
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from loopqwen.io import read, save, digest
from scripts.procedure_panel import Reader
from scripts.procedure_attempts import OUT, ROOT, BUDGET
from scripts.middle_depth_budget import worker


def cohort():
    path = Path("research/data/source-balanced-panel.json")
    books = {}
    for r in read(path)["rows"]:
        if r["source"].startswith("PG19/test/"):
            books.setdefault(
                r["source"],
                dict(
                    source=r["source"],
                    id=r["id"],
                    prefix=r["ids"][:64],
                    target=r["ids"][64:96],
                ),
            )
    if len(books) != 8:
        raise ValueError("expected eight distinct held-out books")
    trained = {r.get("source") for r in read(ROOT / "conversion-training.json")}
    if set(books) & trained:
        raise ValueError("overlapping PG-19 source")
    save(
        ROOT / "prose-continuation.json",
        dict(
            source_sha=digest(path),
            rows=list(books.values()),
            design="First recorded 64-token prefix per held-out book. Next 32 authentic tokens scored by mean teacher-forced negative log-likelihood. Greedy free continuation up to 32 tokens or EOS, including newlines. Exact matches and unique-token count are descriptive, and do not grade open-ended writing quality.",
        ),
    )


def run(arm, guard):
    reader = Reader(arm)
    result = []
    for r in read(ROOT / "prose-continuation.json")["rows"]:
        p, a = r["prefix"], r["target"]
        start = time.perf_counter()
        lg = reader.logits(p + a[:-1], reader.cache())[:, len(p) - 1 :].astype(
            mx.float32
        )
        loss = float(nn.losses.cross_entropy(lg, mx.array([a])).mean())
        nll_seconds = time.perf_counter() - start
        cache = reader.cache()
        lg = reader.logits(p, cache)[:, -1]
        ids = []
        for i in range(32):
            t = int(mx.argmax(lg))
            ids.append(t)
            if t == reader.tok.eos_token_id:
                break
            if i + 1 < 32:
                lg = reader.logits([t], cache)[:, -1]
        result.append(
            dict(
                id=r["id"],
                source=r["source"],
                prefix_tokens=len(p),
                target_tokens=len(a),
                target_nll=loss,
                exact_tokens=sum(x == y for x, y in zip(a, ids)),
                unique_tokens=len(set(ids)),
                ids=ids,
                text=reader.tok.decode(ids),
                nll_seconds=nll_seconds,
                generation_seconds=time.perf_counter() - start - nll_seconds,
            )
        )
        guard()
    save(OUT / "prose" / (arm + ".json"), dict(identity=reader.identity, rows=result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("cohort", "evaluate"))
    p.add_argument("--arm", default="base")
    a = p.parse_args()
    if a.action == "cohort":
        cohort()
    else:
        with worker("procedure", "prose-" + a.arm, root=OUT, budgets=BUDGET) as guard:
            run(a.arm, guard)
