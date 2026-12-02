"""Train and resume the A12 adapters with the registered curriculum on the shared GPU."""

import argparse
import json
import random
import tempfile
import time
from collections import defaultdict
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from loopqwen.io import digest, read, save
from loopqwen.store import Store
from loopqwen.v3 import features, native
from scripts import loopqwen_n1_train as train
from scripts.loopqwen_n2 import full_loss
from scripts.middle_depth_budget import worker
from scripts.native_handoff import logprob, prediction, write_prefix
from scripts.native_pair_probe import schema, fingerprint
from scripts.paired_successor_data import INIT, ROOT, OUT, STORE, episode, stage, worlds


def panel(name):
    expected = {
        Path(p).name: h
        for h, p in (
            line.split()
            for line in (ROOT / "manifests.sha256").read_text().splitlines()
        )
    }
    path = ROOT / (name + ".jsonl")
    if digest(path) != expected[path.name]:
        raise ValueError("panel hash")
    return [json.loads(s) for s in path.read_text().splitlines()]


def assess(net, rows, guard, likelihood=False):
    net.text.eval()
    empty = train.empty_snapshot(net)
    out = []
    for row in rows:
        for j, p in enumerate(row["prefix"]):
            t = defaultdict(float)
            snap = write_prefix(net, p, t)
            for mode, x in (("full", snap), ("gdn", net.mix(snap, empty))):
                costs = defaultdict(float)
                pred = prediction(net, x, row["suffix"], costs)
                r = dict(
                    world=row["id"],
                    n=row["n"],
                    member=j,
                    regime=mode,
                    gold=row["gold"][j],
                    prediction=pred,
                    correct=pred["answer"] == row["gold"][j],
                    times=dict(prefix=sum(t.values()), **costs),
                )
                if likelihood:
                    r["gold_logp"] = logprob(net, x, row["suffix"], r["gold"])
                out.append(r)
                guard()
    return out


def signature(net):
    net.text.eval()
    c = net.new_cache()
    lg = net.feed(net.ids("Night shift locker codes.\nUnit 04: 7281\nAnswer:"), c)
    mx.eval(lg)
    net.text.train()
    return fingerprint({"logits": lg})


def train_arm(args, guard):
    net = native.Native(features.Frozen())
    mx.random.seed(INIT)
    train.install(net.text)
    net.text.train()
    opt = optim.AdamW(learning_rate=1e-5, weight_decay=0)
    opt.init(net.text.trainable_parameters())
    initial = fingerprint(net.text.trainable_parameters())
    store = Store(root=STORE)
    name = "a12/" + args.run
    is_drift = args.run.startswith("drift")
    artifacts = {
        p.name: digest(p)
        for p in (
            ROOT / "registration.md",
            ROOT / "manifests.sha256",
            Path("uv.lock"),
            Path("scripts/paired_successor_data.py"),
            Path(train.__file__),
            Path("scripts/loopqwen_n2.py"),
        )
    }
    arm = "twin" if args.run == "twin" else "mixed"
    state = dict(
        step=0, arm=arm, init=initial, artifacts=artifacts, rolling=[], stage=None
    )

    def next_ids(k):
        return [episode(net, k, i)[0]["id"] for i in range(4)]

    def restore(path):
        st = read(path / "state.json")
        step = st["step"]
        if (
            st["arm"],
            st["init"],
            st["artifacts"],
            st["next_ids"],
            st["next_rng"],
            st["stage"],
        ) != (
            arm,
            initial,
            artifacts,
            next_ids(step + 1),
            INIT + step + 1,
            stage(step),
        ):
            raise ValueError("restoration identity")
        for key, tree in (
            ("adapter", net.text.trainable_parameters()),
            ("optimizer", opt.state),
        ):
            f = path / (key + ".safetensors")
            if digest(f) != st["sha"][key]:
                raise ValueError("checkpoint integrity")
            tensors = mx.load(str(f))
            if schema(tensors) != schema(dict(tree_flatten(tree))):
                raise ValueError("schema " + key)
            if key == "adapter":
                net.text.load_weights(list(tensors.items()), strict=False)
            else:
                opt.state = tree_unflatten(list(tensors.items()))
        for key, tree in (
            ("adapter", net.text.trainable_parameters()),
            ("optimizer", opt.state),
        ):
            if fingerprint(tree) != st["fingerprints"][key]:
                raise ValueError("loaded bytes " + key)
        if signature(net) != st["logits"]:
            raise ValueError("immediate prediction mismatch")
        return st

    parent = (
        name
        if store.get_ref("lineages/" + name + "/latest")
        else ("a12/drift-parent" if is_drift and args.run != "drift-parent" else None)
    )
    if parent:
        with tempfile.TemporaryDirectory() as tmp:
            receipt = store.resume_generation(parent, restore, Path(tmp) / "restore")
            state = receipt["result"]
            save(
                OUT / "restore" / f"{args.run}-{state['step']}.json",
                dict(
                    parent=parent,
                    manifest=receipt["manifest"],
                    step=state["step"],
                    fingerprints=state["fingerprints"],
                    logits=state["logits"],
                    next_ids=state["next_ids"],
                    rollback=receipt["rolled_back"],
                ),
            )
    if args.run == "drift-reference":
        import os
        from scripts.native_replay_investigation import reference

        assert os.environ.get("MLX_SDPA_VJP_FALLBACK") == "1"
        train.native_update = reference
    start = state["step"]
    records = []
    gfs = {
        k: nn.value_and_grad(net.text, f)
        for k, f in [("full", full_loss), ("carry", train.carry_loss)]
    }
    began = time.monotonic()
    for step in range(start + 1, args.until + 1):
        mx.random.seed(INIT + step)
        losses = []
        grads = None
        ids = []
        tick = time.monotonic()
        for i in range(4):
            row, tokens = episode(net, step, i)
            ids.append(row["id"])
            loss, g = gfs["full" if arm == "twin" else row["mixed"]](net.text, *tokens)
            mx.eval(loss, g)
            losses.append(float(loss))
            grads = g if grads is None else tree_map(lambda x, y: x + y, grads, g)
            guard()
        if not all(np.isfinite(losses)):
            raise ValueError("nonfinite loss")
        grads = tree_map(lambda x: x / 4, grads)
        grads, norm = optim.clip_grad_norm(grads, 1)
        if not np.isfinite(float(norm)):
            raise ValueError("nonfinite gradient")
        opt.update(net.text, grads)
        mx.eval(net.text.trainable_parameters(), opt.state)
        records.append(
            dict(
                step=step,
                stage=stage(step),
                episodes=ids,
                losses=losses,
                seconds=time.monotonic() - tick,
            )
        )
        state.update(
            step=step,
            stage=stage(step),
            rolling=(state["rolling"] + [sum(losses) / 4])[-50:],
        )
        if step % 50 == 0 or step == args.until:
            tick = time.monotonic()
            state.update(
                next_ids=next_ids(step + 1),
                next_rng=INIT + step + 1,
                sha={},
                fingerprints={},
                logits=signature(net),
            )
            with tempfile.TemporaryDirectory(dir=STORE.parent) as temp:
                d = Path(temp)
                for key, tree in (
                    ("adapter", net.text.trainable_parameters()),
                    ("optimizer", opt.state),
                ):
                    f = d / (key + ".safetensors")
                    mx.save_safetensors(str(f), dict(tree_flatten(tree)))
                    state["sha"][key] = digest(f)
                    state["fingerprints"][key] = fingerprint(tree)
                save(d / "state.json", state)
                save(d / "updates.json", records)
                published = store.publish_generation(
                    name, step, {f.name: f for f in d.iterdir()}, state
                )
            save(
                OUT / "train" / args.run / f"{step:05d}.json",
                dict(
                    manifest=published["manifest"],
                    sha=state["sha"],
                    init=initial,
                    updates=records,
                    invocation_start=start,
                    invocation_updates=step - start,
                    lifetime_updates=step,
                    checkpoint_seconds=time.monotonic() - tick,
                    invocation_seconds=time.monotonic() - began,
                ),
            )
            print(args.run, step, round(time.monotonic() - began, 2), flush=True)
            records = []
            if (is_drift and step == args.until) or step % 1000 == 0:
                rows = (
                    panel("drift")
                    if is_drift
                    else list(worlds("development-" + str(step), 6, 2, net.ids))
                )
                save(
                    OUT / "development" / f"{args.run}-{step}.json",
                    assess(net, rows, guard, likelihood=is_drift),
                )
                net.text.train()
        guard()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "run",
        choices=(
            "mixed",
            "twin",
            "drift-parent",
            "drift-a",
            "drift-b",
            "drift-restart",
            "drift-reference",
        ),
    )
    ap.add_argument("--until", type=int, required=True)
    a = ap.parse_args()
    assert 0 < a.until <= 5000
    with worker("pair", a.run, root=OUT, budgets={"pair": 21600}) as guard:
        train_arm(a, guard)


if __name__ == "__main__":
    main()
