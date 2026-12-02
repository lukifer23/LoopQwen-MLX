"""A8: train Qwen3.5-0.8B's native GDN state to carry a fact across a boundary (LoRA, adapters only)."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map
from mlx_lm.models.base import create_attention_mask  # noqa: F401
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.gated_delta import normalize_qk
from mlx_lm.models.qwen3_5 import GatedDeltaNet
from mlx_lm.tuner.utils import linear_to_lora_layers

from loopqwen.io import save
from loopqwen.kernels.gdn_backend import native_update
from loopqwen.v3 import evaluate as ev
from loopqwen.v3 import features, native
from scripts import loopqwen_n1 as M
from scripts.loopqwen_n1_common import REPORT, RUN, charged

OUT = REPORT / "train"
KEYS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "linear_attn.in_proj_qkv", "linear_attn.out_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


class CarryGDN(GatedDeltaNet):
    """Training-mode cached GDN: differentiable initial state in, final state out."""

    def __call__(self, inputs, mask=None, cache=None):
        if not self.training:
            return super().__call__(inputs, mask, cache)
        if mask is not None or (cache is not None and cache.lengths is not None):
            raise ValueError("CarryGDN training requires unpadded exact-length sequences")
        B, S, _ = inputs.shape
        qkv = self.in_proj_qkv(inputs)
        z = self.in_proj_z(inputs).reshape(B, S, self.num_v_heads, self.head_v_dim)
        b, a = self.in_proj_b(inputs), self.in_proj_a(inputs)
        conv_state = cache[0] if cache is not None and cache[0] is not None else mx.zeros(
            (B, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype)
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        if cache is not None:
            cache[0] = conv_input[:, -(self.conv_kernel_size - 1):, :]
        conv_out = nn.silu(self.conv1d(conv_input))
        q, k, v = [t.reshape(B, S, h, d) for t, h, d in zip(
            mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
            [self.num_k_heads, self.num_k_heads, self.num_v_heads],
            [self.head_k_dim, self.head_k_dim, self.head_v_dim])]
        q, k = normalize_qk(q, k, inv_scale=self.head_k_dim ** -0.5, eps=1e-6)
        state = cache[1] if cache is not None else None
        out, state = native_update(q, k, v, a, b, self.A_log, self.dt_bias, state)
        if cache is not None:
            cache[1] = state
            cache.advance(S)
        out = self.norm(out, z)
        return self.out_proj(out.reshape(B, S, -1))


def install(text, rank=16):
    for layer in text.model.layers:
        if layer.is_linear:
            object.__setattr__(layer.linear_attn, "__class__", CarryGDN)
    text.freeze()
    linear_to_lora_layers(text, len(text.model.layers), {"rank": rank, "scale": 2.0, "dropout": 0.0, "keys": KEYS})


def logits_of(text, h):
    return text.model.embed_tokens.as_linear(h) if text.args.tie_word_embeddings else text.lm_head(h)


def carry_loss(text, prefix_ids, suffix_ids, ans_ids):
    pc = text.make_cache()
    text.model(mx.array([prefix_ids], mx.int32), cache=pc)
    c2 = text.make_cache()
    for a, b in zip(pc, c2):
        if isinstance(a, ArraysCache):
            b.cache = [a.cache[0], a.cache[1]]            # GDN state only; KV stays empty
    ids = suffix_ids + ans_ids
    h = text.model(mx.array([ids], mx.int32), cache=c2)
    pos = h[:, len(suffix_ids) - 1: len(ids) - 1]
    lg = logits_of(text, pos).astype(mx.float32)
    tgt = mx.array([ans_ids], mx.int32)
    return mx.mean(nn.losses.cross_entropy(lg, tgt))


STAGES = [(1, 1), (1, 2), (1, 4), (2, 4), (3, 4), (6, 4), (12, 4)]


STATE = {"stage": 0, "since": 0}


def stage_of(step=None):
    return STAGES[STATE["stage"]]


def advance(history):
    """Adaptive curriculum: next stage when the last 50 losses average < 0.05, or after 500 updates."""
    STATE["since"] += 1
    if STATE["stage"] < len(STAGES) - 1 and STATE["since"] >= 50 and (
            float(np.mean(history[-50:])) < 0.05 or STATE["since"] >= 500):
        STATE["stage"] += 1
        STATE["since"] = 0
        print("STAGE ->", STAGES[STATE["stage"]], flush=True)


def episode(N, rng, sizes, shuffle_pool=None, digits=4):
    n = rng.choice(sizes)
    w = native.recall_world(rng, n, digits)
    q = rng.randrange(n)
    code = w[q]["code"]
    if shuffle_pool is not None:
        code = f"{rng.randrange(10 ** (digits - 1), 10 ** digits)}"        # label-shuffle control: answer unrelated to the prefix
    return (N.ids(native.recall_prefix_pad(w)), N.ids(native.recall_suffix(w[q]["name"])), N.ids(f" {code}\n"))


def empty_snapshot(N):
    cache = N.new_cache()
    N.feed([N.ids("a")[0]], cache)
    snap = N.snapshot(cache)
    out = []
    for s in snap:
        if s[0] == "gdn":
            out.append(("gdn", [mx.zeros_like(a) for a in s[1]]))
        else:
            out.append(("kv", s[1][..., :0, :], s[2][..., :0, :]))
    return out


def carry_eval(N, text, sizes, n_pairs, guard, tag):
    was = text.training
    text.eval()
    snap0 = empty_snapshot(N)
    res = {}
    for ne in sizes:
        names, recs = M.handoff_eval(N, snap0, M.recall_pairs(ne, n_pairs, 7), guard, seed0=500, prefix_fn=native.recall_prefix_pad)
        s = M.m3_summarize(names, recs)
        c = s["cond"]["all"]
        res[ne] = {k: {"own": c[k]["member_own_correct"], "donor": c[k]["donor_follow"]} for k in ("full", "kv_only", "gdn_only", "gdn_donor", "none", "noise_gdn")}
        res[ne]["valid_full"] = s["valid"]
    if was:
        text.train()
    return res


def ordinary(N):
    ok = 0
    for prompt, gold in ev.ORDINARY:
        cache = N.new_cache()
        lg = N.feed(N.ids(prompt), cache)
        ok += ev.ordinary_correct(gold, N.generate(cache, lg, 24))
    return ok / len(ev.ORDINARY)


def save_ckpt(text, opt, step, root):
    st = {"stage": STATE["stage"], "since": STATE["since"]}
    gen = root / f"gen-{step:05d}"
    gen.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(gen / "adapters.safetensors"), dict(tree_flatten(text.trainable_parameters())))
    mx.save_safetensors(str(gen / "optimizer.safetensors"), dict(tree_flatten(opt.state)))
    save(gen / "state.json", {"step": step, **st})
    save(root / "latest.json", {"directory": gen.name})
    for old in sorted(root.glob("gen-*"))[:-2]:
        shutil.rmtree(old)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="main")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--shuffle", action="store_true", help="label-shuffle control")
    parser.add_argument("--eval-at", default="1000,2000,3000")
    parser.add_argument("--probe", action="store_true", help="measure step time and parity only")
    args = parser.parse_args()
    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    root = RUN / args.tag
    root.mkdir(parents=True, exist_ok=True)
    with charged("train", f"n1/train-{args.tag}") as guard:
        assert mx.default_device() == mx.gpu
        frozen = features.Frozen()
        N = native.Native(frozen)
        text = frozen.text
        # adapters-off parity and base reference before touching anything
        base_ord = ordinary(N)
        probe_ids = N.ids(native.recall_prefix(native.recall_world(random.Random(1), 6)) + native.recall_suffix("Unit 10"))
        cache = N.new_cache(); base_logits = N.feed(probe_ids, cache)
        install(text)
        trainable = sum(v.size for _, v in tree_flatten(text.trainable_parameters()))
        text.eval()
        cache = N.new_cache(); lora_logits = N.feed(probe_ids, cache)
        text.train()
        parity = float(mx.max(mx.abs(base_logits.astype(mx.float32) - lora_logits.astype(mx.float32))))
        info = {"trainable_parameters": trainable, "adapters_off_parity_max_abs": parity, "base_ordinary_acc": base_ord,
                "device": str(mx.default_device())}
        print(info, flush=True)
        # training-path parity: CarryGDN native op vs the stock kernel path on the same tokens
        text.eval(); c1 = N.new_cache(); l_eval = N.feed(probe_ids, c1); text.train()
        pc = text.make_cache(); h = text.model(mx.array([probe_ids], mx.int32), cache=pc)
        l_train = logits_of(text, h[:, -1:])[:, 0]
        info["train_vs_eval_path_max_abs"] = float(mx.max(mx.abs(l_train.astype(mx.float32) - l_eval.astype(mx.float32))))
        print(info, flush=True)
        opt = optim.AdamW(learning_rate=args.lr, weight_decay=0.0)
        start = 0
        if (root / "latest.json").is_file() and not args.probe:
            from loopqwen.io import read
            gen = root / read(root / "latest.json")["directory"]
            text.load_weights(list(mx.load(str(gen / "adapters.safetensors")).items()), strict=False)
            from mlx.utils import tree_unflatten
            opt.state = tree_unflatten(list(mx.load(str(gen / "optimizer.safetensors")).items()))
            sj = read(gen / "state.json")
            start = sj["step"]
            STATE["stage"], STATE["since"] = sj.get("stage", 0), sj.get("since", 0)
            info["resumed_from_step"] = start
            print("resumed from", start, flush=True)
        rng = random.Random(f"n1-train:{args.tag}:{start}")
        vg = nn.value_and_grad(text, lambda m, p, s, a: carry_loss(m, p, s, a))
        history = []
        evals = json.load(open(out / "summary.json"))["evals"] if (start and (out / "summary.json").is_file()) else {}
        evals = {int(k): v for k, v in evals.items()}
        eval_at = {int(x) for x in args.eval_at.split(",")}
        t0 = time.monotonic()
        for step in range(start + 1, args.steps + 1):
            grads, loss_sum = None, 0.0
            for _ in range(args.accum):
                n_units, digits = stage_of(step)
                sizes = (n_units,) if STATE['stage'] < len(STAGES) - 1 else (3, 6, 12)
                p, s, a = episode(N, rng, sizes, shuffle_pool=True if args.shuffle else None, digits=digits)
                loss, g = vg(text, p, s, a)
                mx.eval(loss, g)
                loss_sum += float(loss)
                grads = g if grads is None else tree_map(lambda x, y: x + y, grads, g)
            grads = tree_map(lambda x: x / args.accum, grads)
            grads, _ = optim.clip_grad_norm(grads, 1.0)
            opt.update(text, grads)
            mx.eval(text.parameters(), opt.state)
            history.append(loss_sum / args.accum)
            advance(history)
            if step % 25 == 0:
                guard()
                print(f"step {step} loss {np.mean(history[-25:]):.4f} {time.monotonic() - t0:.0f}s", flush=True)
            if args.probe and step >= 6:
                info["seconds_per_update"] = (time.monotonic() - t0) / step
                break
            if step % 100 == 0 and step not in eval_at:
                save_ckpt(text, opt, step, root)
            if step % 300 == 0 and step not in eval_at:
                text.eval(); acc = ordinary(N); text.train()
                print(f"GUARD step {step} ordinary {acc:.3f} stage {stage_of(step)}", flush=True)
                if acc < 0.40:
                    info["stopped"] = "ordinary-capability guard"
                    break
            if step in eval_at:
                save_ckpt(text, opt, step, root)
                if step % 300 != 0 or step in eval_at:
                    pass
                evals[step] = carry_eval(N, text, (3, 6, 12, 24), 40, guard, args.tag)
                evals[step]["ordinary_acc"] = (text.eval(), ordinary(N), text.train())[1]
                print("EVAL", step, json.dumps({n: (round(v["gdn_only"]["own"], 2), round(v["gdn_only"]["donor"], 2), round(v["full"]["own"], 2)) for n, v in evals[step].items() if isinstance(v, dict) and "gdn_only" in v}), "ord", evals[step]["ordinary_acc"], flush=True)
                save(out / "summary.json", {"info": info, "evals": evals, "loss_history": history[-200:], "steps_done": step, "shuffle": args.shuffle})
        info["peak_memory_gib"] = round(mx.get_peak_memory() / 2**30, 3)
        save(out / "summary.json", {"info": info, "evals": evals, "loss_history": history[-400:], "steps_done": len(history), "shuffle": args.shuffle})
    print(json.dumps(info))


if __name__ == "__main__":
    main()
