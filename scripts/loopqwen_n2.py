"""n2: twin (full-cache) vs mixed-carry LoRA arms on the identical episode stream, plus retention and cost (A9)."""

from __future__ import annotations

import argparse
import json
import random
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from loopqwen.io import read, save
from loopqwen.v3 import features, native
from scripts import loopqwen_n1 as M
from scripts import loopqwen_n1_train as T1
from scripts.loopqwen_n2_common import REPORT, RUN, charged

PANEL = "research/diagnostics/loopqwen-n2/mc_panel.json"
SIZES = (3, 6, 12, 24)
CONDS = ("full", "kv_only", "gdn_only", "none")


def full_loss(text, prefix_ids, suffix_ids, ans_ids):
    ids = prefix_ids + suffix_ids + ans_ids
    h = text.model(mx.array([ids], mx.int32), cache=text.make_cache())
    pos = h[:, len(prefix_ids) + len(suffix_ids) - 1: len(ids) - 1]
    lg = T1.logits_of(text, pos).astype(mx.float32)
    return mx.mean(nn.losses.cross_entropy(lg, mx.array([ans_ids], mx.int32)))


def lite_eval(N, text, sizes, n_pairs, guard):
    """Own-correct for full/kv_only/gdn_only/none and donor-follow for gdn_donor, frozen pair seed."""
    was = text.training
    text.eval()
    snap0 = T1.empty_snapshot(N)
    res = {}
    for ne in sizes:
        pairs = M.recall_pairs(ne, n_pairs, 11)
        tally = {c: [0, 0] for c in CONDS}
        donor = [0, 0]
        for pi, p in enumerate(pairs):
            q = p["q"]
            suffix = N.ids(native.recall_suffix(p["a"][q]["name"]))
            gold = {"a": p["a"][q]["code"], "b": p["b"][q]["code"]}
            S = {}
            for key in ("a", "b"):
                cache = N.restore(snap0)
                N.feed(N.ids(native.recall_prefix_pad(p[key])), cache)
                S[key] = N.snapshot(cache)
            for me, other in (("a", "b"), ("b", "a")):
                own, don = S[me], S[other]
                specs = {"full": own, "kv_only": N.mix(snap0, own), "gdn_only": N.mix(own, snap0), "none": snap0,
                         "gdn_donor": N.mix(don, snap0)}
                for name, spec in specs.items():
                    cache = N.restore(spec)
                    out = M.recall_parse(N.generate(cache, N.feed(suffix, cache), 8))
                    if name == "gdn_donor":
                        donor[0] += out == gold[other]
                        donor[1] += 1
                    else:
                        tally[name][0] += out == gold[me]
                        tally[name][1] += 1
            if pi % 15 == 0:
                guard()
        res[ne] = {c: tally[c][0] / tally[c][1] for c in CONDS}
        res[ne]["gdn_donor_follow"] = donor[0] / donor[1]
        res[ne]["n"] = tally["full"][1]
    if was:
        text.train()
    return res


def mc_scores(N, text, items, guard, partial=None):
    """Length-normalised log-likelihood choice; returns per-item correct (0/1). ``partial`` makes it resumable."""
    was = text.training
    text.eval()
    out = list(read(partial)["done"]) if partial is not None and partial.is_file() else []
    for i, it in enumerate(items):
        if i < len(out):
            continue
        ctx = N.ids(f"Question: {it['q']}\nAnswer:")
        best, pick = -1e30, -1
        for k, ch in enumerate(it["c"]):
            cids = N.ids(" " + ch)
            ids = ctx + cids
            h = text.model(mx.array([ids], mx.int32), cache=text.make_cache())
            lg = T1.logits_of(text, h[:, len(ctx) - 1: len(ids) - 1]).astype(mx.float32)
            lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
            tok = mx.take_along_axis(lp, mx.array([cids], mx.int32)[..., None], axis=-1).sum()
            score = float(tok) / max(len(ch), 1)
            if score > best:
                best, pick = score, k
        out.append(int(pick == it["a"]))
        if i % 25 == 0:
            if partial is not None:
                save(partial, {"done": out})
            guard()
    if was:
        text.train()
    return out


def boot(diff, reps=10_000, seed=31027):
    rng = np.random.default_rng(seed)
    d = np.asarray(diff, float)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(reps)]
    return {"diff": float(d.mean()) * 100, "lo": float(np.percentile(m, 2.5)) * 100, "hi": float(np.percentile(m, 97.5)) * 100}


def load_arm(text, gen):
    text.load_weights(list(mx.load(str(gen / "adapters.safetensors")).items()), strict=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["mixed", "twin", "n1ref"], required=True)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--eval-at", default="1250,2500")
    ap.add_argument("--pairs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--final-sizes", default="3,6,12,24,48")
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    out = REPORT / a.arm
    out.mkdir(parents=True, exist_ok=True)
    root = RUN / a.arm
    root.mkdir(parents=True, exist_ok=True)
    items = json.load(open(PANEL))
    with charged("train" if a.arm != "n1ref" else "measure", f"n2/{a.arm}") as guard:
        assert mx.default_device() == mx.gpu
        frozen = features.Frozen()
        N = native.Native(frozen)
        text = frozen.text
        base_file = REPORT / "base_mc.json"
        if base_file.is_file():
            base_mc = read(base_file)["correct"]
        else:
            base_mc = mc_scores(N, text, items, guard, REPORT / 'base_mc.partial.json')
            save(base_file, {"correct": base_mc, "acc": float(np.mean(base_mc))})
        T1.install(text)
        info = {"arm": a.arm, "seed": a.seed, "base_mc_acc": float(np.mean(base_mc)), "device": str(mx.default_device())}
        print(info, flush=True)

        def evaluate(step, sizes):
            r = {"carry": lite_eval(N, text, sizes, a.pairs, guard)}
            mc = mc_scores(N, text, items, guard)
            r["mc_acc"] = float(np.mean(mc))
            r["mc_vs_base"] = boot(np.array(mc) - np.array(base_mc))
            text.eval(); r["ordinary_acc"] = T1.ordinary(N); text.train()
            print("EVAL", a.arm, step, json.dumps({n: {k: round(v, 2) for k, v in x.items() if k != "n"} for n, x in r["carry"].items()}), "mc", round(r["mc_acc"], 3), r["mc_vs_base"], "ord", r["ordinary_acc"], flush=True)
            return r

        if a.arm == "n1ref":
            gen = RUN.parent / "loopqwen-n1" / "main" / read(RUN.parent / "loopqwen-n1" / "main" / "latest.json")["directory"]
            load_arm(text, gen)
            res = evaluate(5000, [int(x) for x in a.final_sizes.split(",")])
            save(out / "summary.json", {"info": info, "evals": {"5000": res}})
            return
        opt = optim.AdamW(learning_rate=a.lr, weight_decay=0.0)
        start, evals, sched = 0, {}, []
        if (root / "latest.json").is_file() and not a.probe:
            gen = root / read(root / "latest.json")["directory"]
            load_arm(text, gen)
            opt.state = tree_unflatten(list(mx.load(str(gen / "optimizer.safetensors")).items()))
            sj = read(gen / "state.json")
            start = sj["step"]
            T1.STATE["stage"], T1.STATE["since"] = sj["stage"], sj["since"]
            if (out / "summary.json").is_file():
                prev = read(out / "summary.json")
                evals, sched = {int(k): v for k, v in prev["evals"].items()}, prev.get("stage_steps", [])
            print("resumed from", start, flush=True)
        if a.arm == "twin":
            sched = read(REPORT / "mixed" / "summary.json")["stage_steps"]
        text.train()
        vg_carry = nn.value_and_grad(text, lambda m, p, s, x: T1.carry_loss(m, p, s, x))
        vg_full = nn.value_and_grad(text, lambda m, p, s, x: full_loss(m, p, s, x))
        eval_at = {int(x) for x in a.eval_at.split(",")}
        history, t0 = [], time.monotonic()
        for step in range(start + 1, a.steps + 1):
            # episodes depend only on (seed, step, micro-batch index) so both arms see the same stream
            if a.arm == "twin":
                T1.STATE["stage"] = sum(1 for s in sched if s < step)
            grads, carry_losses = None, []
            for mb in range(4):
                rng = random.Random(f"n2:{a.seed}:{step}:{mb}")
                n_units, digits = T1.stage_of()
                sizes = (n_units,) if T1.STATE["stage"] < len(T1.STAGES) - 1 else (3, 6, 12)
                p, s, x = T1.episode(N, rng, sizes, digits=digits)
                carry = a.arm == "mixed" and mb % 2 == 0
                loss, g = (vg_carry if carry else vg_full)(text, p, s, x)
                mx.eval(loss, g)
                if carry:
                    carry_losses.append(float(loss))
                grads = g if grads is None else tree_map(lambda u, v: u + v, grads, g)
            grads = tree_map(lambda u: u / 4, grads)
            grads, _ = optim.clip_grad_norm(grads, 1.0)
            opt.update(text, grads)
            mx.eval(text.parameters(), opt.state)
            if a.arm == "mixed":
                history.append(float(np.mean(carry_losses)))
                before = T1.STATE["stage"]
                T1.advance(history)
                if T1.STATE["stage"] != before:
                    sched.append(step)
            if step % 25 == 0:
                guard()
                print(f"step {step} {a.arm} loss {np.mean(history[-25:]) if history else 0:.4f} stage {T1.STATE['stage']} {time.monotonic() - t0:.0f}s", flush=True)
            if a.probe and step >= 4:
                print("seconds/update", (time.monotonic() - t0) / (step - start))
                return
            if step % 100 == 0 or step in eval_at:
                T1.save_ckpt(text, opt, step, root)
            if step in eval_at:
                evals[step] = evaluate(step, SIZES if step != a.steps else [int(x) for x in a.final_sizes.split(",")])
                save(out / "summary.json", {"info": info, "evals": evals, "stage_steps": sched, "steps_done": step})
                if evals[step]["ordinary_acc"] < 0.40:
                    info["stopped"] = "ordinary-capability guard"
                    break
        info["peak_memory_gib"] = round(mx.get_peak_memory() / 2**30, 3)
        save(out / "summary.json", {"info": info, "evals": evals, "stage_steps": sched})


if __name__ == "__main__":
    main()
