"""Lineage n1 (A7): Qwen3.5-0.8B's native recurrent state. Stages: m1, m2, m3."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from loopqwen.io import save
from loopqwen.v3 import corpus, diagset, features, native, worlds
from loopqwen.v3 import evaluate as ev
from scripts.loopqwen_n1_common import REPORT, charged

OUT = REPORT / "measure"


def make_cases(seed, T, n, banned):
    worlds.MAX_TRANSITIONS = max(worlds.MAX_TRANSITIONS, T)
    out = []
    for c in worlds.generate("routing", int(n * 1.6) + 20, seed=seed, transitions=T):
        g = corpus.structural_group(c)
        if g in banned:
            continue
        c["group"] = g
        out.append(c)
        if len(out) >= n:
            break
    return out


def exemplars(mode):
    cs = [make_cases("n1-exemplars", T, 1, frozenset())[0] for T in (2, 3, 4)]
    return native.exemplar_block(cs, mode, js=[1, 1, 2])


# ------------------------------------------------------------------------ M1
def m1(args):
    banned, _ = diagset.prior_groups_and_effective()
    out = OUT / "m1"
    out.mkdir(parents=True, exist_ok=True)
    with charged("measure", "n1/m1") as guard:
        assert mx.default_device() == mx.gpu
        frozen = features.Frozen()
        N = native.Native(frozen)
        rows = []
        for mode, maxtok, stops in (("answer", 8, None), ("trace", 70, N.eos_blank)):
            snapE = N.snapshot(_run(N, exemplars(mode)))
            for T in range(1, 9):
                cases = make_cases(f"n1-m1-{T}", T, args.n, banned)
                ok = []
                for c in cases:
                    cache = N.restore(snapE)
                    lg = N.feed(N.ids(native.single_prompt(c)), cache)
                    text = N.generate(cache, lg, maxtok, stops)
                    ok.append(native.parse(text) == c["endpoint"]["label"])
                    rows.append({"mode": mode, "T": T, "group": c["group"], "ok": bool(ok[-1]), "text": text[:200]})
                guard()
                print(mode, T, round(float(np.mean(ok)), 3), len(ok), flush=True)
        summary = {}
        for mode in ("answer", "trace"):
            summary[mode] = {}
            for T in range(1, 9):
                r = [x for x in rows if x["mode"] == mode and x["T"] == T]
                v = [x["ok"] for x in r]
                ci = ev.paired_bootstrap(np.array(v, float), np.zeros(len(v)), [x["group"] for x in r], 10000, 31027)
                summary[mode][T] = {"acc": float(np.mean(v)), "lo": ci["lo"], "hi": ci["hi"], "n": len(v), "groups": ci["units"]}
        save(out / "summary.json", {"device": str(mx.default_device()), "n_per_T": args.n, "summary": summary,
                                    "peak_memory_gib": round(mx.get_peak_memory() / 2**30, 3)})
        with (out / "records.jsonl").open("w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    print(json.dumps(summary, indent=0)[:1500])


# ------------------------------------------------------------------------ M2
def probe_layer(X, y, groups, seed=0, shuffle=False, steps=200):
    import mlx.nn as nn
    from mlx.optimizers import Adam

    train = np.array([corpus.bucket(g) < 70 for g in groups])
    rng = np.random.default_rng(seed)
    ytr = y[train].copy()
    if shuffle:
        ytr = rng.permutation(ytr)
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-3
    Xtr, Xte = (X[train] - mu) / sd, (X[~train] - mu) / sd
    mx.random.seed(seed)
    W = nn.Linear(X.shape[1], 16)
    opt = Adam(learning_rate=3e-3)

    def loss(m, a, b):
        return mx.mean(nn.losses.cross_entropy(m(a), b)) + 1e-3 * mx.sum(m.weight ** 2)

    vg = nn.value_and_grad(W, loss)
    a, b = mx.array(Xtr), mx.array(ytr)
    for _ in range(steps):
        _, g = vg(W, a, b)
        opt.update(W, g)
        mx.eval(W.parameters(), opt.state)
    pred = np.array(mx.argmax(W(mx.array(Xte)), -1))
    return float((pred == y[~train]).mean()), int((~train).sum()), int(train.sum()), float((np.bincount(ytr, minlength=16).argmax() == y[~train]).mean())


def m2(args):
    banned, _ = diagset.prior_groups_and_effective()
    out = OUT / "m2"
    out.mkdir(parents=True, exist_ok=True)
    with charged("measure", "n1/m2") as guard:
        assert mx.default_device() == mx.gpu
        frozen = features.Frozen()
        N = native.Native(frozen)
        snapE = N.snapshot(_run(N, exemplars("carry-rep")))
        res = {"current": {}, "start": {}, "shuffle_current": {}, "majority_current": {}, "n_test": {}}
        for j in range(1, 6):
            cases = make_cases(f"n1-m2-{j}", j, args.n, banned)
            X = np.zeros((len(cases), 25, 1024), np.float32)
            for i, c in enumerate(cases):
                taps = N.forward_taps(N.ids(native.carry_prefix(c, j) + "\n"), N.restore(snapE))
                X[i] = np.stack([np.array(t[0, -1].astype(mx.float32)) for t in taps])
            cur = np.array([ord(c["states"][j - 1]["label"]) - 65 for c in cases])
            start = np.array([ord(c["instance"]["nodes"][c["instance"]["start"]]) - 65 for c in cases])
            groups = [c["group"] for c in cases]
            guard()
            res["current"][j], res["start"][j], res["shuffle_current"][j] = [], [], []
            for layer in range(25):
                a, nte, ntr, maj = probe_layer(X[:, layer], cur, groups)
                res["current"][j].append(a)
                res["start"][j].append(probe_layer(X[:, layer], start, groups)[0])
                res["shuffle_current"][j].append(probe_layer(X[:, layer], cur, groups, shuffle=True)[0] if layer % 4 == 0 else None)
            res["majority_current"][j], res["n_test"][j] = maj, nte
            print("j", j, "n_test", nte, "current by layer", [round(v, 2) for v in res["current"][j]], flush=True)
            guard()
        save(out / "summary.json", {"device": str(mx.default_device()), "n_per_j": args.n, "layers": "0..23 = residual after block, 24 = after final norm", **res})
    for j in range(1, 6):
        print("start j", j, [round(v, 2) for v in res["start"][j]])


def m2b(args):
    """Position controls: end of the moves sentence (carry prefix) and the answer position of a full prompt."""
    banned, _ = diagset.prior_groups_and_effective()
    out = OUT / "m2b"
    out.mkdir(parents=True, exist_ok=True)
    with charged("measure", "n1/m2b") as guard:
        assert mx.default_device() == mx.gpu
        frozen = features.Frozen()
        N = native.Native(frozen)
        snapC = N.snapshot(_run(N, exemplars("carry-rep")))
        snapA = N.snapshot(_run(N, exemplars("answer")))
        res = {"moves_end_current": {}, "answer_position_final": {}, "majority_moves_end": {}, "majority_answer": {}}
        for j in range(1, 5):
            done = out / f"j{j}.json"
            if done.is_file():
                d = json.load(open(done))
                for k in res:
                    res[k][j] = d[k]
                continue
            cases = make_cases(f"n1-m2b-{j}", j, args.n, banned)
            Xm = np.zeros((len(cases), 25, 1024), np.float32)
            Xa = np.zeros((len(cases), 25, 1024), np.float32)
            for i, c in enumerate(cases):
                pre = native.carry_prefix(c, j).split("\n\nThe shift ends here")[0]
                tm = N.forward_taps(N.ids(pre), N.restore(snapC))
                Xm[i] = np.stack([np.array(t[0, -1].astype(mx.float32)) for t in tm])
                ta = N.forward_taps(N.ids(native.single_prompt(c) + "FINAL:"), N.restore(snapA))
                Xa[i] = np.stack([np.array(t[0, -1].astype(mx.float32)) for t in ta])
            cur = np.array([ord(c["states"][j - 1]["label"]) - 65 for c in cases])
            fin = np.array([ord(c["endpoint"]["label"]) - 65 for c in cases])
            groups = [c["group"] for c in cases]
            guard()
            r1 = [probe_layer(Xm[:, l], cur, groups) for l in range(25)]
            r2 = [probe_layer(Xa[:, l], fin, groups) for l in range(25)]
            res["moves_end_current"][j] = [x[0] for x in r1]
            res["answer_position_final"][j] = [x[0] for x in r2]
            res["majority_moves_end"][j], res["majority_answer"][j] = r1[0][3], r2[0][3]
            save(out / f"j{j}.json", {k: res[k][j] for k in res})
            print("j", j, "moves-end current", [round(v, 2) for v in res["moves_end_current"][j]], flush=True)
            print("j", j, "answer-pos final ", [round(v, 2) for v in res["answer_position_final"][j]], flush=True)
            guard()
        save(out / "summary.json", {"device": str(mx.default_device()), "n_per_j": args.n, **res})


# ------------------------------------------------------------------------ M3
def patch_layers(base, donor, layers):
    return [donor[i] if (i in layers and base[i][0] == "gdn") else base[i] for i in range(len(base))]


def build_pairs(T, j, n, banned, rng, rep=True):
    pairs = []
    for c in worlds.generate("routing", 9000, seed=f"n1-m3-{T}-{j}", transitions=T):
        g = corpus.structural_group(c)
        if g in banned:
            continue
        twin = corpus.edit_prefix(c, j, rng)
        if twin is None:
            continue
        t = twin[0]
        if native.carry_suffix(c, j, rep) != native.carry_suffix(t, j, rep):
            continue
        c["group"] = g
        pairs.append((c, t))
        if len(pairs) >= n:
            break
    return pairs


def m3_config(N, snapE, nE, pairs, j, rep, guard):
    names = ["full", "donor_full", "gdn_only", "gdn_donor", "kv_only", "kv_donor", "none", "noise_gdn"] + [f"gdn_donor_g{k}" for k in range(6)]
    groups = [N.gdn[k * 3:(k + 1) * 3] for k in range(6)]
    recs = []
    for pi, (a, b) in enumerate(pairs):
        suffix = N.ids(native.carry_suffix(a, j, rep))
        S = {}
        for key, case in (("a", a), ("b", b)):
            cache = N.restore(snapE)
            N.feed(N.ids(native.carry_prefix(case, j) + "\n"), cache)
            S[key] = N.snapshot(cache)
        gold = {"a": a["endpoint"]["label"], "b": b["endpoint"]["label"]}
        rec = {"pair": pi, "group": a["group"], "j": j, "T": len(a["instance"]["moves"]), "gold": gold, "out": {}}
        for me, other in (("a", "b"), ("b", "a")):
            own, don = S[me], S[other]
            base_gdn = N.mix(own, snapE)
            specs = {"full": own, "donor_full": don, "gdn_only": base_gdn, "gdn_donor": N.mix(don, snapE),
                     "kv_only": N.mix(snapE, own), "kv_donor": N.mix(snapE, don), "none": snapE,
                     "noise_gdn": N.mix(N.noised(own, don, 1000 + pi), snapE)}
            for k, g in enumerate(groups):
                specs[f"gdn_donor_g{k}"] = patch_layers(base_gdn, don, set(g))
            for name in names:
                cache = N.restore(specs[name])
                lg = N.feed(suffix, cache)
                rec["out"].setdefault(name, {})[me] = native.parse(N.generate(cache, lg, 10))
        recs.append(rec)
        if pi % 20 == 0:
            guard()
    return names, recs


def m3_summarize(names, recs):
    out = {"pairs": len(recs), "valid": 0, "cond": {}}
    valid = [r for r in recs if r["out"]["full"]["a"] == r["gold"]["a"] and r["out"]["full"]["b"] == r["gold"]["b"]]
    out["valid"] = len(valid)
    for label, rs in (("valid", valid), ("all", recs)):
        out["cond"][label] = {}
        for name in names:
            own = [(r["out"][name]["a"] == r["gold"]["a"]) and (r["out"][name]["b"] == r["gold"]["b"]) for r in rs]
            ownm = [x for r in rs for x in ((r["out"][name]["a"] == r["gold"]["a"]), (r["out"][name]["b"] == r["gold"]["b"]))]
            follow = [x for r in rs for x in ((r["out"][name]["a"] == r["gold"]["b"]), (r["out"][name]["b"] == r["gold"]["a"]))]
            out["cond"][label][name] = {"pair_own_correct": float(np.mean(own)) if rs else None,
                                        "member_own_correct": float(np.mean(ownm)) if rs else None,
                                        "donor_follow": float(np.mean(follow)) if rs else None}
    if valid:
        groups = [r["group"] for r in valid]
        fol = lambda name: np.array([float(r["out"][name]["a"] == r["gold"]["b"]) for r in valid])
        out["follow_minus_none"] = {n: ev.paired_bootstrap(fol(n), fol("none"), groups, 10000, 31027) for n in ("donor_full", "gdn_donor", "kv_donor")}
    return out


def m3(args):
    banned, _ = diagset.prior_groups_and_effective()
    out = OUT / "m3"
    out.mkdir(parents=True, exist_ok=True)
    configs = [tuple(map(int, c.split(":"))) for c in args.configs.split(",")]
    with charged("measure", "n1/m3") as guard:
        assert mx.default_device() == mx.gpu
        frozen = features.Frozen()
        N = native.Native(frozen)
        mode = "carry-rep" if args.rep else "carry-norep"
        snapE = N.snapshot(_run(N, exemplars(mode)))
        for T, j in configs:
            done = out / f"T{T}-j{j}-{'rep' if args.rep else 'norep'}.json"
            if done.is_file():
                continue
            pairs = build_pairs(T, j, args.n, banned, random.Random(f"n1-m3:{T}:{j}"), args.rep)
            names, recs = m3_config(N, snapE, None, pairs, j, args.rep, guard)
            summ = m3_summarize(names, recs)
            save(done, {"T": T, "j": j, "rep": args.rep, "device": str(mx.default_device()), "summary": summ, "records": recs})
            v = summ["cond"]["valid"]
            print(f"T{T} j{j} pairs {summ['pairs']} valid {summ['valid']}", {k: (round(x["member_own_correct"], 2), round(x["donor_follow"], 2)) for k, x in v.items() if x["member_own_correct"] is not None}, flush=True)


# ------------------------------------------------------------------ M3b recall
import re as _re


def recall_pairs(n_entities, n_pairs, seed):
    rng = random.Random(f"n1-m3b:{n_entities}:{seed}")
    out = []
    for i in range(n_pairs):
        w = native.recall_world(rng, n_entities)
        q = rng.randrange(n_entities)
        w2 = [dict(u) for u in w]
        while w2[q]["code"] == w[q]["code"]:
            w2[q]["code"] = f"{rng.randrange(1000, 10000)}"
        out.append({"a": w, "b": w2, "q": q, "group": f"w{n_entities}-{i}", "pos": q / max(n_entities - 1, 1)})
    return out


def recall_exemplars():
    rng = random.Random("n1-m3b-exemplars")
    parts = []
    for n in (4, 6, 8):
        w = native.recall_world(rng, n)
        q = rng.randrange(n)
        parts.append(native.recall_prefix(w) + native.recall_suffix(w[q]["name"]) + f" {w[q]['code']}\n\n")
    return "".join(parts)


def recall_parse(text):
    m = _re.search(r"\d{4}", text)
    return m.group(0) if m else None


def handoff_eval(N, snapE, pairs, guard, seed0=0, prefix_fn=None):
    prefix_fn = prefix_fn or native.recall_prefix
    names = ["full", "donor_full", "gdn_only", "gdn_donor", "kv_only", "kv_donor", "none", "noise_gdn"] + [f"gdn_donor_g{k}" for k in range(6)]
    groups = [N.gdn[k * 3:(k + 1) * 3] for k in range(6)]
    recs = []
    for pi, p in enumerate(pairs):
        q = p["q"]
        suffix = N.ids(native.recall_suffix(p["a"][q]["name"]))
        gold = {"a": p["a"][q]["code"], "b": p["b"][q]["code"]}
        S = {}
        for key in ("a", "b"):
            cache = N.restore(snapE)
            N.feed(N.ids(prefix_fn(p[key])), cache)
            S[key] = N.snapshot(cache)
        rec = {"pair": pi, "group": p["group"], "n_entities": len(p["a"]), "pos": p["pos"], "gold": gold, "out": {}}
        for me, other in (("a", "b"), ("b", "a")):
            own, don = S[me], S[other]
            base_gdn = N.mix(own, snapE)
            specs = {"full": own, "donor_full": don, "gdn_only": base_gdn, "gdn_donor": N.mix(don, snapE),
                     "kv_only": N.mix(snapE, own), "kv_donor": N.mix(snapE, don), "none": snapE,
                     "noise_gdn": N.mix(N.noised(own, don, seed0 + pi), snapE)}
            for k, g in enumerate(groups):
                specs[f"gdn_donor_g{k}"] = patch_layers(base_gdn, don, set(g))
            for name in names:
                cache = N.restore(specs[name])
                lg = N.feed(suffix, cache)
                rec["out"].setdefault(name, {})[me] = recall_parse(N.generate(cache, lg, 8))
        recs.append(rec)
        if pi % 15 == 0:
            guard()
    return names, recs


def m3b(args):
    out = OUT / "m3b"
    out.mkdir(parents=True, exist_ok=True)
    with charged("measure", "n1/m3b") as guard:
        assert mx.default_device() == mx.gpu
        frozen = features.Frozen()
        N = native.Native(frozen)
        snapE = N.snapshot(_run(N, recall_exemplars()))
        for ne in [int(x) for x in args.sizes.split(",")]:
            done = out / f"N{ne}.json"
            if done.is_file():
                continue
            names, recs = handoff_eval(N, snapE, recall_pairs(ne, args.n, 0), guard)
            summ = m3_summarize(names, recs)
            save(done, {"entities": ne, "device": str(mx.default_device()), "summary": summ, "records": recs})
            v = summ["cond"]["valid"]
            print(f"N{ne} pairs {summ['pairs']} valid {summ['valid']}", {k: (round(x["member_own_correct"], 2), round(x["donor_follow"], 2)) for k, x in v.items() if x["member_own_correct"] is not None}, flush=True)


def _run(N, text):
    cache = N.new_cache()
    N.feed(N.ids(text), cache)
    return cache


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("m1")
    a.add_argument("--n", type=int, default=120)
    b = sub.add_parser("m2")
    b.add_argument("--n", type=int, default=600)
    c = sub.add_parser("m2b")
    c.add_argument("--n", type=int, default=500)
    d = sub.add_parser("m3")
    d.add_argument("--n", type=int, default=200)
    d.add_argument("--configs", default="2:1,3:1,3:2")
    d.add_argument("--norep", dest="rep", action="store_false")
    e = sub.add_parser("m3b")
    e.add_argument("--n", type=int, default=60)
    e.add_argument("--sizes", default="3,6,12,24")
    args = parser.parse_args()
    {"m1": m1, "m2": m2, "m2b": m2b, "m3": m3, "m3b": m3b}[args.cmd](args)


if __name__ == "__main__":
    main()
