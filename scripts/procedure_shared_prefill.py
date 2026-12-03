"""Compare independent evidence ingest against reusing the common token prefix of two editions."""

import statistics
import time
import mlx.core as mx
from loopqwen.io import read, save
from loopqwen.procedure_depth import (
    install_adapter,
    write,
    hidden,
    fork,
    logits,
    ask,
    sync_cache,
)
from loopqwen.v3.features import Frozen
from scripts.procedure_fit import RELEASE
from scripts.procedure_attempts import ROOT, OUT, BUDGET
from scripts.middle_depth_budget import worker


def run(f, guard):
    install_adapter(f.text)
    f.text.load_weights(str(RELEASE / "rules-w2.safetensors"), strict=False)
    f.text.eval()
    records = []
    for i, world in enumerate(read(ROOT / "rules-evaluation.json")[:16]):
        docs = [f.tokenizer.encode(doc) for doc in world["documents"]]
        n = next(
            (j for j, (a, b) in enumerate(zip(*docs)) if a != b), min(map(len, docs))
        )
        questions = [f.tokenizer.encode(q) for q in world["questions"]]
        modes = ("independent", "shared") if i % 2 == 0 else ("shared", "independent")
        pair = {}
        for mode in modes:
            mx.synchronize()
            start = time.perf_counter()
            if mode == "independent":
                states = [write(f.text, d, 2) for d in docs]
            else:
                shared = write(f.text, docs[0][:n], 2)
                states = []
                for d in docs:
                    state = fork(f.text, shared, 2, 2)
                    if n < len(d):
                        hidden(f.text, mx.array([d[n:]]), 2, state)
                    states.append(state)
            for state in states:
                sync_cache(state)
            written = time.perf_counter()
            predictions = []
            vectors = []
            for state in states:
                for question in questions:
                    predictions.append(ask(f.text, f.tokenizer, state, 2, 1, question))
            done = time.perf_counter()
            for state in states:
                for question in questions:
                    vector = logits(f.text, question, 1, fork(f.text, state, 2, 1))
                    mx.eval(vector)
                    vectors.append(vector)
            pair[mode] = (predictions, vectors)
            records.append(
                dict(
                    world=world["id"],
                    mode=mode,
                    common_tokens=n,
                    lengths=list(map(len, docs)),
                    write_seconds=written - start,
                    total_seconds=done - start,
                    correct=sum(
                        p["pick"] == v
                        for p, v in zip(
                            predictions, sum(world["answers"], []), strict=True
                        )
                    ),
                    outputs=[p["ids"] for p in predictions],
                )
            )
            guard()
        diffs = [
            (a - b)
            for a, b in zip(pair["shared"][1], pair["independent"][1], strict=True)
        ]
        records[-1]["rms_logits"] = [float(mx.sqrt((d * d).mean())) for d in diffs]
        records[-1]["max_abs_logits"] = [float(mx.abs(d).max()) for d in diffs]
        records[-1]["matching_sequences"] = sum(
            a["ids"] == b["ids"]
            for a, b in zip(pair["shared"][0], pair["independent"][0], strict=True)
        )
    save(
        OUT / "shared-prefill.json",
        dict(
            rows=records,
            median_job_seconds={
                k: statistics.median(
                    r["total_seconds"] for r in records if r["mode"] == k
                )
                for k in modes
            },
        ),
    )


if __name__ == "__main__":
    with worker("procedure", "shared-prefill", root=OUT, budgets=BUDGET) as guard:
        run(Frozen(), guard)
