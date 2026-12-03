"""Fit the native shared-visit generalist on complete answers and continuation targets."""

import argparse
import math
import random
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from loopqwen.episodic import project
from loopqwen.generalist import load_native
from loopqwen.io import digest, read, save
from loopqwen.store import Store
from scripts.generalist_material import DATA, ROOT, OUT, lines
from scripts.middle_depth_budget import worker
from scripts.procedure_release import publish_delta

STORE = Path("checkpoints/generalist/store")
RELEASE = Path("adapters/generalist")
BUDGET = {"fit": 21600, "eval": 21600}


def minibatch(records):
    inputs = [x["p"] + x["a"][:-1] for x in records]
    width = max(map(len, inputs))
    batch = mx.array([a + [0] * (width - len(a)) for a in inputs])
    pos = []
    example = []
    labels = []
    for i, r in enumerate(records):
        pos.extend(range(len(r["p"]) - 1, len(inputs[i])))
        example.extend([i] * len(r["a"]))
        labels.extend(r["a"])
    return batch, mx.array(example), mx.array(pos), mx.array(labels)


def loss(net, batch, example, pos, labels):
    hidden = net.hidden(batch)
    selected = hidden[example, pos]
    return nn.losses.cross_entropy(
        project(net.text, selected).astype(mx.float32), labels
    ).mean()


def fit(seed, until):
    spec = read(ROOT / "training.json")
    path = DATA / "training.jsonl"
    if digest(path) != spec["sha256"]:
        raise ValueError("training corpus changed")
    rows = list(lines(path))
    if until > len(rows) or until % 96:
        raise ValueError("unsupported horizon")
    if seed != 12031:
        # Keep exposures in each curriculum segment matched between the independent fits.
        rng = random.Random(seed)
        for i in range(0, len(rows), 96):
            part = rows[i : i + 96]
            rng.shuffle(part)
            rows[i : i + 96] = part
    ident = dict(
        seed=seed,
        data=spec["sha256"],
        design=digest(ROOT / "study.json"),
        donor="dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
        runtime=digest(Path("loopqwen/generalist.py")),
        objective=digest(Path(__file__)),
    )
    store = Store(root=STORE)
    line = f"generalist/seed-{seed}"
    with worker("fit", f"generalist-{seed}-{until}", root=OUT, budgets=BUDGET) as guard:
        model, _ = load_native(candidate=True, seed=seed)
        model.train()
        schedule = optim.linear_schedule(8e-6, 8e-5, 48)
        opt = optim.AdamW(learning_rate=schedule, weight_decay=0.01)
        opt.init(model.trainable_parameters())
        count = 0
        seconds = 0
        if store.get_ref("lineages/" + line + "/latest"):
            generation = store.generations(line)[0]
            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp) / "gen"
                store.materialize(generation["manifest"], d)
                meta = read(d / "state.json")
                if meta["identity"] != ident:
                    raise ValueError("incompatible fit identity")
                count, seconds = meta["examples"], meta["seconds"]
                model.load_weights(str(d / "adapter.safetensors"), strict=False)
                opt.state = tree_unflatten(
                    list(mx.load(str(d / "optimizer.safetensors")).items())
                )
                if int(opt.state["step"]) != count // 2:
                    raise ValueError("optimizer cursor")
        vg = nn.value_and_grad(model, loss)
        stats = []
        while count < until:
            batch = minibatch(rows[count : count + 2])
            start = time.monotonic()
            value, g = vg(model, *batch)
            g, norm = optim.clip_grad_norm(g, 1.0)
            opt.update(model, g)
            mx.eval(value, norm, model.trainable_parameters(), opt.state)
            dt = time.monotonic() - start
            if not all(math.isfinite(float(v)) for v in (value, norm)):
                raise ArithmeticError("nonfinite update")
            stats.append(
                dict(
                    start=count,
                    rows=[
                        (r["family"], r["source_id"]) for r in rows[count : count + 2]
                    ],
                    tokens=batch[-1].size,
                    loss=float(value),
                    norm=float(norm),
                    seconds=dt,
                )
            )
            count += 2
            seconds += dt
            guard()
            if count % 96 == 0:
                with tempfile.TemporaryDirectory() as tmp:
                    d = Path(tmp)
                    meta = dict(
                        identity=ident,
                        examples=count,
                        seconds=seconds,
                        gate=float(mx.tanh(model.gate)),
                        trainables=sum(
                            x.size
                            for _, x in tree_flatten(model.trainable_parameters())
                        ),
                    )
                    save(d / "state.json", meta)
                    for k, v in (
                        ("adapter", model.trainable_parameters()),
                        ("optimizer", opt.state),
                    ):
                        mx.save_safetensors(
                            str(d / (k + ".safetensors")), dict(tree_flatten(v))
                        )
                    gen = store.publish_generation(
                        line, count, {p.name: p for p in d.iterdir()}, meta
                    )
                    if count in (96, 768, 3072, 6144, 12288):
                        publish_delta(
                            d / "adapter.safetensors",
                            RELEASE / f"seed-{seed}-{count}.safetensors",
                            meta,
                            gen["manifest"],
                        )
                    save(
                        OUT / "fit" / f"{seed}-{count}.json",
                        dict(**meta, manifest=gen["manifest"], records=stats),
                    )
                print(
                    count,
                    round(seconds, 2),
                    sum(r["tokens"] for r in stats),
                    round(float(value), 3),
                    flush=True,
                )
                stats = []


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=12031)
    parser.add_argument("--until", type=int, required=True)
    args = parser.parse_args()
    fit(args.seed, args.until)
