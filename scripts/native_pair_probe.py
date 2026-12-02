"""Exact replay and charged throughput of matched n2 updates on the original n1 trainer."""

import argparse
import hashlib
import json
import random
import tempfile
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from loopqwen.io import digest, read, save
from loopqwen.store import Store
from loopqwen.v3 import features, native
from scripts import loopqwen_n1 as recall
from scripts import loopqwen_n1_train as train
from scripts.loopqwen_n2 import full_loss
from scripts.middle_depth_budget import worker
from scripts.native_handoff import prediction, timed, write_prefix
from scripts.native_handoff_panel import ROOT, identity

CONFIG = ROOT / "resume-probe.json"
OUT = Path("docs/measurements/native-pair-probe")
WORK = Path("checkpoints/native-pair-probe")


def episode(net, cfg, step, mb):
    index = cfg["probe_stage_by_step"][(step - 1) % len(cfg["probe_stage_by_step"])]
    units, digits = cfg["curriculum"][index]
    rng = random.Random(f"paired:{cfg['data_seed']}:{step}:{mb}")
    prefix, suffix, answer = train.episode(net, rng, [units], digits=digits)
    row = {
        "global_update": step,
        "microbatch": mb,
        "stage": index,
        "prefix": identity(prefix),
        "suffix": identity(suffix),
        "answer_ids": answer,
        "loss_start": len(prefix) + len(suffix) - 1,
        "loss_length": len(answer),
        "prefix_length": len(prefix),
        "suffix_length": len(suffix),
        "mixed_objective": cfg["objectives"][mb],
    }
    return dict(id=identity(row), **row), (prefix, suffix, answer)


def schema(tensors):
    return {k: (v.shape, v.dtype) for k, v in tensors.items()}


def fingerprint(tree):
    h = hashlib.sha256()
    for k, v in sorted(tree_flatten(tree)):
        h.update(json.dumps([k, list(v.shape), str(v.dtype)]).encode())
        h.update(np.asarray(v.reshape(-1).view(mx.uint8)).tobytes())
    return h.hexdigest()


def evaluate(net, cfg, step):
    net.text.eval()
    p = recall.recall_pairs(6, 1, f"n2-dev/{cfg['eval_seed']}/{step}")[0]
    empty = train.empty_snapshot(net)
    times = defaultdict(float)
    out = []
    for m in ("a", "b"):
        snap = write_prefix(net, net.ids(native.recall_prefix_pad(p[m])), times)
        target = p[m][p["q"]]
        suffix = net.ids(native.recall_suffix(target["name"]))
        for condition, x in (("full", snap), ("gdn", net.mix(snap, empty))):
            pred = prediction(net, x, suffix, times)
            out.append(
                {
                    "condition": condition,
                    "member": m,
                    "gold": target["code"],
                    "prediction": pred,
                }
            )
    net.text.train()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=["continuous", "interrupted", "twin"])
    parser.add_argument("--until", type=int, choices=[6, 12], default=12)
    args = parser.parse_args()
    cfg = read(CONFIG)
    run = args.run
    arm = "twin" if run == "twin" else "mixed"
    lineage = f"native-pair-probe/{run}"
    artifacts = {
        p.name: digest(p)
        for p in [
            CONFIG,
            Path(__file__),
            Path(train.__file__),
            Path("scripts/loopqwen_n2.py"),
            Path("uv.lock"),
        ]
    }
    with worker(
        "probe", run, root=OUT, budgets={"probe": cfg["max_probe_worker_seconds"]}
    ) as guard:
        net = native.Native(features.Frozen())
        mx.random.seed(cfg["init_seed"])
        train.install(net.text)
        net.text.train()
        opt = optim.AdamW(
            learning_rate=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
        )
        opt.init(net.text.trainable_parameters())
        initial = fingerprint(net.text.trainable_parameters())
        store = Store(root=WORK / "store")
        state = {
            "global_step": 0,
            "rolling_loss": [],
            "stage": 0,
            "init": initial,
            "artifacts": artifacts,
            "arm": arm,
        }

        def restore(path):
            st = read(path / "state.json")
            if (
                st["artifacts"] != artifacts
                or st["init"] != initial
                or st["arm"] != arm
            ):
                raise ValueError("resume identity")
            for name, target in (
                ("adapters", net.text.trainable_parameters()),
                ("optimizer", opt.state),
            ):
                blob = path / (name + ".safetensors")
                if digest(blob) != st["hashes"][name]:
                    raise ValueError(name + " hash")
                tensors = mx.load(str(blob))
                if schema(tensors) != schema(dict(tree_flatten(target))):
                    raise ValueError(name + " tensor schema")
                if name == "adapters":
                    net.text.load_weights(list(tensors.items()), strict=False)
                else:
                    opt.state = tree_unflatten(list(tensors.items()))
            if [
                episode(net, cfg, st["global_step"] + 1, i)[0]["id"] for i in range(4)
            ] != st["next_episode_ids"]:
                raise ValueError("episode cursor mismatch")
            return st

        if store.get_ref(f"lineages/{lineage}/latest"):
            with tempfile.TemporaryDirectory(dir=WORK) as folder:
                state = store.resume_generation(lineage, restore, folder)["result"]
        start = state["global_step"]
        vg = {
            name: nn.value_and_grad(net.text, fn)
            for name, fn in (("carry", train.carry_loss), ("full", full_loss))
        }
        audit = []

        def publish():
            with tempfile.TemporaryDirectory(dir=WORK) as folder:
                path = Path(folder)
                names = {}
                for name, tree in (
                    ("adapters", net.text.trainable_parameters()),
                    ("optimizer", opt.state),
                ):
                    file = path / (name + ".safetensors")
                    mx.save_safetensors(str(file), dict(tree_flatten(tree)))
                    names[name] = digest(file)
                state["hashes"] = names
                save(path / "state.json", state)
                return store.publish_generation(
                    lineage,
                    state["global_step"],
                    {f.name: f for f in path.iterdir()},
                    state,
                )["manifest"]

        for step in range(start + 1, args.until + 1):
            # No forward or optimizer stochasticity. Each update owns its full MLX RNG key.
            mx.random.seed(cfg["init_seed"] + step)
            episodes = [episode(net, cfg, step, i) for i in range(cfg["accum"])]
            losses = []
            grads = None
            times = defaultdict(float)
            with timed(times, "update"):
                for row, tokens in episodes:
                    guard()
                    objective = "full" if arm == "twin" else row["mixed_objective"]
                    loss, g = vg[objective](net.text, *tokens)
                    mx.eval(loss, g)
                    losses.append(float(loss))
                    grads = (
                        g if grads is None else tree_map(lambda a, b: a + b, grads, g)
                    )
                grads = tree_map(lambda a: a / cfg["accum"], grads)
                grads, _ = optim.clip_grad_norm(grads, cfg["clip_norm"])
                opt.update(net.text, grads)
                mx.eval(net.text.trainable_parameters(), opt.state)
            if not all(np.isfinite(losses)):
                raise ValueError("nonfinite loss")
            state.update(
                global_step=step,
                stage=episodes[0][0]["stage"],
                rolling_loss=(state["rolling_loss"] + [float(np.mean(losses))])[-50:],
                next_mlx_seed=cfg["init_seed"] + step + 1,
                next_episode_ids=[
                    episode(net, cfg, step + 1, i)[0]["id"] for i in range(4)
                ],
            )
            record = {
                "step": step,
                "episodes": [r for r, t in episodes],
                "losses": losses,
                "seconds": dict(times),
            }
            if step in (6, 12):
                with timed(times, "checkpoint"):
                    record["manifest"] = publish()
                with timed(times, "evaluation"):
                    record["eval"] = evaluate(net, cfg, step)
                record.update(
                    adapter=fingerprint(net.text.trainable_parameters()),
                    optimizer=fingerprint(opt.state),
                    next_episode_ids=state["next_episode_ids"],
                    seconds=dict(times),
                )
            audit.append(record)
            save(
                OUT / f"{run}-{start}-{args.until}.json",
                {
                    "invocation_updates": step - start,
                    "lifetime_updates": step,
                    "init": initial,
                    "audit": audit,
                },
            )
            guard(force=True)


if __name__ == "__main__":
    main()
