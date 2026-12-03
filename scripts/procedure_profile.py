"""Synchronize each boundary on an enrolled update and a complete document-to-answer job."""

import resource
import statistics
import tempfile
import time
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from loopqwen.io import read, save
from loopqwen.v3 import features
from scripts.procedure_attempts import ROOT, OUT, BUDGET
from scripts.procedure_fit import fork, write, sync_cache
from scripts.routing_successor import install, hidden
from scripts.loopqwen_n1_train import logits_of
from scripts.middle_depth_budget import worker, sample


def profile(f, load_seconds, guard):
    text, tok = f.text, f.tokenizer
    mx.random.seed(62117)
    install(text)
    text.train()
    row = read(ROOT / "matched-training.json")[0]
    tic = time.perf_counter()
    doc, q, a = [
        tok.encode(x) for x in (row["doc"], row["question"], " " + row["answer"] + "\n")
    ]
    token_seconds = time.perf_counter() - tic

    def objective(model, selected):
        c = fork(model, write(model, doc, 2), 2, 1)
        h = hidden(model, mx.array([q + a[:-1]]), 1, c)
        start = len(q) - 1
        logits = (
            logits_of(model, h[:, start:])
            if selected
            else logits_of(model, h)[:, start:]
        ).astype(mx.float32)
        return nn.losses.cross_entropy(logits, mx.array([a])).mean()

    vg = nn.value_and_grad(text, objective)
    records = {}
    for name, selected in (("full", False), ("selected", True)):
        times = []
        for _ in range(3):
            mx.synchronize()
            start = time.perf_counter()
            loss, g = vg(text, selected)
            mx.eval(loss, g)
            times.append(time.perf_counter() - start)
        records[name] = dict(
            loss=float(loss), times=times, gradient=dict(tree_flatten(g))
        )
    a0 = records["full"].pop("gradient")
    a1 = records["selected"].pop("gradient")
    norm = lambda vals: float(
        mx.sqrt(sum(mx.sum(x.astype(mx.float32) ** 2) for x in vals))
    )
    rel = norm([a0[k] - a1[k] for k in a0]) / norm(a0.values())
    opt = optim.AdamW(learning_rate=1e-4, weight_decay=0)
    start = time.perf_counter()
    g, _ = optim.clip_grad_norm(g, 1)
    opt.update(text, g)
    mx.eval(text.trainable_parameters(), opt.state)
    opt_s = time.perf_counter() - start
    with tempfile.TemporaryDirectory() as tmp:
        start = time.perf_counter()
        for name, tree in (
            ("weights", text.trainable_parameters()),
            ("optimizer", opt.state),
        ):
            mx.save_safetensors(
                str(Path(tmp) / (name + ".safetensors")), dict(tree_flatten(tree))
            )
        io_s = time.perf_counter() - start
    text.eval()
    rows = []
    for j in range(9):
        start = time.perf_counter()
        c = write(text, doc, 2)
        sync_cache(c)
        t1 = time.perf_counter()
        reader = fork(text, c, 2, 1)
        sync_cache(reader)
        t2 = time.perf_counter()
        h = hidden(text, mx.array([q]), 1, reader)
        mx.eval(h)
        t3 = time.perf_counter()
        lg = logits_of(text, h)
        mx.eval(lg)
        t4 = time.perf_counter()
        t = int(mx.argmax(lg[0, -1]))
        t5 = time.perf_counter()
        rest = []
        for _ in range(5):
            if t == tok.eos_token_id or "\n" in tok.decode([t]):
                break
            h = hidden(text, mx.array([[t]]), 1, reader)
            t = int(mx.argmax(logits_of(text, h)[0, -1]))
            rest.append(t)
        t6 = time.perf_counter()
        rows.append(
            dict(
                write=t1 - start,
                copy=t2 - t1,
                prefill=t3 - t2,
                head=t4 - t3,
                sampling=t5 - t4,
                remaining_decode=t6 - t5,
                seconds=t6 - start,
            )
        )
        guard()
    save(
        OUT / "step-profile.json",
        dict(
            loading=load_seconds,
            tokenization=token_seconds,
            loss_and_grad=records,
            relative_gradient_l2=rel,
            optimizer=opt_s,
            checkpoint_io=io_s,
            target_tokens=len(a),
            end_to_end=rows,
            warm_median=statistics.median(x["seconds"] for x in rows[1:]),
            rss_highwater=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            resources=sample(),
        ),
    )


if __name__ == "__main__":
    with worker(
        "procedure", "profile-update-and-job", root=OUT, budgets=BUDGET
    ) as guard:
        start = time.perf_counter()
        f = features.Frozen()
        mx.synchronize()
        profile(f, time.perf_counter() - start, guard)
