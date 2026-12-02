"""Localize A10 replay drift and price MLX-LM's differentiable reference recurrence."""

import argparse
import os
import tempfile
import time
from pathlib import Path

import mlx.core as mx
from mlx import nn, optimizers
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm.models.gated_delta import compute_g, gated_delta_ops

from loopqwen.io import digest, read, save
from loopqwen.kernels.gdn_backend import native_update
from loopqwen.store import Store
from loopqwen.v3 import features, native
from scripts import loopqwen_n1_train as train
from scripts.loopqwen_n2 import full_loss
from scripts.middle_depth_budget import worker
from scripts.native_pair_probe import (
    CONFIG,
    OUT,
    WORK,
    episode,
    evaluate,
    fingerprint,
    schema,
)


def reference(q, k, v, a, b, A, dt, state=None):
    gamma = compute_g(A, a, dt)
    beta = mx.sigmoid(b)
    if state is None:
        state = mx.zeros((q.shape[0], v.shape[2], v.shape[3], q.shape[3]), mx.float32)
    chunks = []
    for start in range(0, q.shape[1], 8):
        sl = slice(start, start + 8)
        out, state = mx.checkpoint(gated_delta_ops)(
            q[:, sl].astype(mx.float32),
            k[:, sl].astype(mx.float32),
            v[:, sl],
            gamma[:, sl],
            beta[:, sl],
            state,
        )
        chunks.append(out.astype(q.dtype))
    return mx.concatenate(chunks, axis=1), state


def primitives():
    mx.random.seed(31031)
    shape = (1, 13, 16, 128)
    args = [mx.random.normal(shape) * 0.06 for _ in range(3)]
    args += [mx.random.normal(shape[:-1]) * 0.1 for _ in range(2)]
    args += [mx.random.normal((16,)) * 0.1 for _ in range(2)]
    args.append(mx.random.normal((1, 16, 128, 128)) * 0.05)
    cot = [mx.random.normal(shape), mx.random.normal(args[-1].shape)]

    def run(fn):
        out, grads = mx.vjp(fn, args, cot)
        mx.eval(out, grads)
        return out, grads

    def err(a, b):
        return [float(mx.abs(x - y).max()) for x, y in zip(a, b)]

    ref, rg = run(reference)
    _, rg2 = run(reference)
    out, g = run(native_update)
    _, g2 = run(native_update)
    return {
        "inputs": ["q", "k", "v", "a", "b", "A_log", "dt_bias", "incoming_state"],
        "native_repeat_max_abs": err(g, g2),
        "reference_repeat_max_abs": err(rg, rg2),
        "native_reference_max_abs": err(g, rg),
        "forward_max_abs": err(out, ref),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=[
            "primitives",
            "native-parent",
            "reference-price-mixed",
            "reference-price-twin",
            "reference-continuous",
            "reference-resume",
        ],
    )
    parser.add_argument("--trial", type=int, default=0, choices=(0, 1))
    a = parser.parse_args()
    cfg = read(CONFIG)
    out = OUT / "investigation"
    with worker("probe", a.mode, root=OUT, budgets={"probe": 600}) as guard:
        if a.mode == "primitives":
            save(out / "primitives.json", primitives())
            return
        if os.environ.get("PYTHONHASHSEED") != "0":
            raise ValueError("pin Python hash order")
        net = native.Native(features.Frozen())
        mx.random.seed(cfg["init_seed"])
        train.install(net.text)
        net.text.train()
        opt = optimizers.AdamW(learning_rate=cfg["learning_rate"], weight_decay=0)
        opt.init(net.text.trainable_parameters())
        store = Store(root=WORK / "store")
        line = "native-pair-probe/reference-repair"
        if a.mode.startswith("reference"):
            if os.environ.get("MLX_SDPA_VJP_FALLBACK") != "1":
                raise ValueError("reference attention gradient required")
            train.native_update = reference
        start = 0
        rolling = []
        if a.mode in ("native-parent", "reference-resume"):
            source_line, step = (
                ("native-pair-probe/continuous", 6)
                if a.mode == "native-parent"
                else (line, 1)
            )
            manifest = next(
                g["manifest"]
                for g in store.generations(source_line)
                if g["step"] == step
            )
            with tempfile.TemporaryDirectory(dir=WORK) as folder:
                d = Path(folder) / "gen"
                store.materialize(manifest, d)
                state = read(d / "state.json")
                for name, tree in [
                    ("adapters", net.text.trainable_parameters()),
                    ("optimizer", opt.state),
                ]:
                    path = d / (name + ".safetensors")
                    assert digest(path) == state["hashes"][name]
                    tensors = mx.load(str(path))
                    assert schema(tensors) == schema(dict(tree_flatten(tree)))
                    if name == "adapters":
                        net.text.load_weights(list(tensors.items()), strict=False)
                    else:
                        opt.state = tree_unflatten(list(tensors.items()))
                start = state["global_step"]
                rolling = state["rolling_loss"]
        vg = {
            k: nn.value_and_grad(net.text, fn)
            for k, fn in (("full", full_loss), ("carry", train.carry_loss))
        }
        records = []
        end = 7 if a.mode == "native-parent" else 2
        if a.mode.startswith("reference-price"):
            end = cfg["probe_updates"]
        for step in range(start + 1, end + 1):
            mx.random.seed(cfg["init_seed"] + step)
            grads = None
            losses = []
            ids = []
            mx.synchronize()
            t = time.monotonic()
            for i in range(4):
                row, tokens = episode(net, cfg, step, i)
                ids.append(row["id"])
                objective = "full" if a.mode == "reference-price-twin" else row["mixed_objective"]
                loss, g = vg[objective](net.text, *tokens)
                mx.eval(loss, g)
                losses.append(float(loss))
                grads = g if grads is None else tree_map(lambda a, b: a + b, grads, g)
                guard(force=True)
            grads = tree_map(lambda a: a / 4, grads)
            grads, norm = optimizers.clip_grad_norm(grads, 1.0)
            opt.update(net.text, grads)
            mx.eval(net.text.trainable_parameters(), opt.state)
            seconds = time.monotonic() - t
            rolling = rolling + [sum(losses) / 4]
            next_ids = [episode(net, cfg, step + 1, i)[0]["id"] for i in range(4)]
            r = {
                "step": step,
                "stage": row["stage"],
                "episodes": ids,
                "losses": losses,
                "rolling_loss": rolling,
                "gradient": fingerprint(grads),
                "gradient_norm": float(norm),
                "optimizer": fingerprint(opt.state),
                "adapters": fingerprint(net.text.trainable_parameters()),
                "next_ids": next_ids,
                "seconds": seconds,
                "eval": evaluate(net, cfg, step),
                "init_seed": cfg["init_seed"],
                "peak_mlx": mx.get_peak_memory(),
            }
            if a.mode == "reference-continuous":
                with tempfile.TemporaryDirectory(dir=WORK) as folder:
                    d = Path(folder)
                    hashes = {}
                    for name, tree in (
                        ("adapters", net.text.trainable_parameters()),
                        ("optimizer", opt.state),
                    ):
                        file = d / (name + ".safetensors")
                        mx.save_safetensors(str(file), dict(tree_flatten(tree)))
                        hashes[name] = digest(file)
                    st = {
                        "global_step": step,
                        "rolling_loss": rolling,
                        "stage": row["stage"],
                        "next_episode_ids": next_ids,
                        "next_mlx_seed": cfg["init_seed"] + step + 1,
                        "hashes": hashes,
                        "config": digest(CONFIG),
                    }
                    save(d / "state.json", st)
                    r["manifest"] = store.publish_generation(
                        line, step, {p.name: p for p in d.iterdir()}, st
                    )["manifest"]
            records.append(r)
            save(
                out / f"{a.mode}-{a.trial}.json",
                {
                    "start_step": start,
                    "lifetime_updates": step,
                    "invocation_updates": step - start,
                    "records": records,
                },
            )


if __name__ == "__main__":
    main()
