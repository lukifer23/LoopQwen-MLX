"""Check simultaneous callers of two immutable compact revisions on one exclusive GPU."""

import hashlib
import time
import psutil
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
    proc = psutil.Process()

    def footprint():
        return dict(active_mlx=mx.get_active_memory(), rss=proc.memory_info().rss)

    mx.synchronize()
    cost = {"before": footprint()}
    start = time.perf_counter()
    probe = mem.restore_bank(paths[0], sha)
    mx.eval(probe)
    cost.update(
        restore_seconds=time.perf_counter() - start,
        raw_bytes=probe.nbytes,
        serialized_bytes=paths[0].stat().st_size,
        after_restore=footprint(),
    )
    start = time.perf_counter()
    suffix = f.text.model.embed_tokens(mx.array([queries[0]]))
    prefix = net.expand(net.norm(probe))[None].astype(suffix.dtype)
    mx.eval(prefix, suffix)
    cost.update(
        expansion_and_embedding_seconds=time.perf_counter() - start,
        prefix_bytes=prefix.nbytes,
        after_expand=footprint(),
    )
    start = time.perf_counter()
    cache = f.text.make_cache()
    h = f.text.model(
        None, input_embeddings=mx.concatenate([prefix, suffix], axis=1), cache=cache
    )
    mx.eval(h)
    cost.update(
        prefill_seconds=time.perf_counter() - start,
        reader_cache_bytes=sum(c.nbytes for c in cache),
        after_prefill=footprint(),
    )
    start = time.perf_counter()
    score = mem.project(f.text, h[:, -1])
    mx.eval(score)
    cost["projection_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    cost["first_id"] = int(mx.argmax(score))
    cost["sample_seconds"] = time.perf_counter() - start
    del probe, cache, h, score, prefix, suffix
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
            component_profile=cost,
            serial=serial,
            concurrent=concurrent,
            serving="Concurrent callers, private immutable states, one in-process serialized Metal lane.",
        ),
    )


if __name__ == "__main__":
    with worker("procedure", "concurrent-revisions", root=OUT, budgets=BUDGET) as guard:
        run(Frozen(), guard)
