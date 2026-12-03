"""Check simultaneous callers of two immutable compact revisions on one exclusive GPU."""

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
import mlx.core as mx
import numpy as np
from loopqwen import episodic as mem
from loopqwen.io import digest, read, save
from loopqwen.v3.features import Frozen
from scripts.procedure_attempts import ROOT, OUT, BUDGET
from scripts.procedure_bank import BANKS
from scripts.procedure_fit import RELEASE
from scripts.middle_depth_budget import worker


def run(f, guard):
    path = RELEASE / "bank-paired.safetensors"
    net = mem.EpisodicWriter(f.hidden_size)
    net.load_weights(str(path))
    net.eval()
    sha = digest(path)
    row = read(ROOT / "bank-public-queries.json")[0]
    paths = [BANKS / "paired" / (k + ".safetensors") for k in row["paths"]]
    fingerprints = [digest(p) for p in paths]
    queries = [f.tokenizer.encode(q) for q in row["questions"]]
    lock = Lock()

    def submit(edition, q, barrier=None):
        start = time.monotonic()
        if barrier:
            barrier.wait(timeout=15)
        with paths[edition].open("rb") as stream:
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != fingerprints[edition]
            ):
                raise ValueError("wrong edition")
        with lock:
            service = time.monotonic()
            state = mem.restore_bank(paths[edition], sha)
            h = mem.read_prefix(f.text, net, state, queries[q])
            logit = mem.project(f.text, h[:, -1]).astype(mx.float32)
            mx.eval(logit)
            pred = mem.generate(f.text, f.tokenizer, net, state, queries[q])
            cpu = np.asarray(logit)
            result = dict(
                edition=edition,
                query=q,
                revision=fingerprints[edition],
                logits=hashlib.sha256(cpu.tobytes()).hexdigest(),
                ids=pred["ids"],
                queue_seconds=service - start,
                total_seconds=time.monotonic() - start,
            )
        return result

    serial = [submit(e, q) for q in (0, 1) for e in (0, 1)]
    concurrent = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for q in (0, 1):
            barrier = Barrier(2)
            fs = [pool.submit(submit, e, q, barrier) for e in (0, 1)]
            concurrent.extend(f.result() for f in fs)
            guard()
    for a, b in zip(serial, concurrent, strict=True):
        if (a["logits"], a["ids"]) != (b["logits"], b["ids"]):
            raise ValueError("fork contamination")
    if serial[0]["logits"] == serial[1]["logits"]:
        raise ValueError("two revisions indistinguishable on the test query")
    save(
        OUT / "revision-isolation.json",
        dict(
            serial=serial,
            concurrent=concurrent,
            serving="Concurrent callers, private immutable states, one in-process serialized Metal lane.",
        ),
    )


if __name__ == "__main__":
    with worker("procedure", "concurrent-revisions", root=OUT, budgets=BUDGET) as guard:
        run(Frozen(), guard)
