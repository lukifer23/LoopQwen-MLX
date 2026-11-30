"""Lineage m1: hidden-history memory. Stages: ``fixture``, ``build`` (freeze), ``fit``, ``eval``."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from loopqwen.io import save
from loopqwen.v3 import corpus, memory as M, worlds
from scripts.loopqwen_v3_common import REPORT, RUN

OUT = REPORT / "memory"
DATA = RUN / "memory"
SEED = "m1"
TARGETS = {"hp3": 150, "hp6": 200, "vis": 100, "noeffect": 100, "unseen": 100, "relabel": 100, "six": 300}
DEV = {"hp3": 100, "hp6": 100}


def fixture():
    def inst(pct, extra=()):
        return {"family": "ledger", "template": "discount", "query": 0,
                "items": [{"name": "bolt", "stock": 1, "price": 2}, {"name": "crate", "stock": 0, "price": 3},
                          {"name": "nut", "stock": 0, "price": 2}],
                "moves": [{"kind": "total_discount", "value": pct}, *extra]}
    out = {}
    for pct in (10, 20):
        pre, full = inst(pct), inst(pct, [{"kind": "receive", "item": 0, "value": 2}])
        rows = {}
        for name, ref in (("execute", worlds.execute), ("execute_alt", worlds.execute_alt)):
            rows[name] = {"prefix_state": ref(pre)["states"][-1], "final": ref(full)["endpoint"]}
        out[f"discount_{pct}"] = rows
    same = all(out["discount_10"][r]["prefix_state"] == out["discount_20"][r]["prefix_state"] for r in ("execute", "execute_alt"))
    diff = out["discount_10"]["execute"]["final"]["total"], out["discount_20"]["execute"]["final"]["total"]
    out["visible_state_identical"], out["answers"] = same, list(diff)
    out["references_agree"] = all(out[f"discount_{p}"]["execute"] == out[f"discount_{p}"]["execute_alt"] for p in (10, 20))
    return out


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build(args):
    t0 = time.monotonic()
    fx = fixture()
    assert fx["visible_state_identical"] and fx["references_agree"] and fx["answers"] == [5, 4], fx
    panels, stats = {}, {}
    # depth-3 panels are drawn from all groups, then dev/test are split by group; training excludes them
    for name, depth, split, unseen in (("hp3", 3, (1, 2), False), ("vis", 3, (1, 2), False),
                                       ("noeffect", 3, (1, 2), False), ("unseen", 3, (1, 2), True)):
        want = 900 if name == "hp3" else TARGETS[name] + (DEV.get(name, 0))
        pairs, counts = M.build_pairs(name, want, SEED, depth, split, allow_unseen=unseen, bucket=(0, 100))
        panels[name], stats[name] = pairs, counts
    p6, c6 = M.build_pairs("hp6", TARGETS["hp6"], SEED, 6, 3, bucket=(82, 100))
    d6, _ = M.build_pairs("hp6", DEV["hp6"], SEED + "-dev", 6, 3, bucket=(70, 82))
    panels["hp6"], stats["hp6"] = p6, c6
    panels["dev_hp6_raw"] = d6
    by_dev = lambda p: corpus.bucket(p["group"]) % 2 == 0
    dev_rows = {}
    for name in ("hp3", "hp6"):
        pairs = panels[name]
        if name == "hp3":
            dev = [p for p in pairs if by_dev(p)][:DEV[name]]
            test = [p for p in pairs if not by_dev(p)][:TARGETS[name]]
        else:
            dev, test = panels["dev_hp6_raw"][:DEV[name]], pairs[:TARGETS[name]]
        dev_rows[name], panels[name] = dev, test
    # relabelling slice: hp3 test pairs with the item lines permuted (same pair, new entity order)
    rng = random.Random(f"{SEED}:relabel")
    relabel = []
    for p in panels["hp3"]:
        perm = [1, 2, 0] if rng.random() < 0.5 else [2, 0, 1]
        a, b = M.permute_items(p["a"], perm), M.permute_items(p["b"], perm)
        if a and b and p["j"]:
            q = dict(p, panel="relabel", a=a, b=b, pair=worlds.stable({"relabel": p["pair"], "perm": perm})[:14])
            if M.visible(a["states"][p["j"] - 1]) == M.visible(b["states"][p["j"] - 1]) and M.answer_of(a, p["query"]) != M.answer_of(b, p["query"]):
                relabel.append(q)
    panels["relabel"] = relabel[: TARGETS["relabel"]]
    panels.pop("dev_hp6_raw")
    rows, failures = M.freeze(panels)
    drows, dfail = M.freeze({f"dev_{k}": v for k, v in dev_rows.items()})
    # six-operation single cases (complete-state bar), held-out groups
    six = []
    for c in M.stream_cases(f"{SEED}:six", 6):
        if corpus.bucket(M.group_of(c)) >= 82:
            six.append({"case": c, "group": M.group_of(c)})
        if len(six) >= TARGETS["six"]:
            break
    test_groups = {r["group"] for r in rows} | {M.group_of(x["case"]) for x in six}
    held_groups = {M.group_of(p[k]) for v in list(panels.values()) + list(dev_rows.values()) for p in v for k in ("a", "b")}
    held_groups |= {M.group_of(x["case"]) for x in six}
    train_spec = {"seed": f"{SEED}:train", "depths": [1, 2, 3], "templates": ["discount", "flat", "transfer"],
                  "excluded_groups": sorted(held_groups), "primitives": {"discount": list(worlds.DISCOUNT_PCTS), "fee": list(worlds.FEE_PCTS)},
                  "unseen_primitive_value": 15}
    frozen = {"fixture": fx, "targets": TARGETS, "achieved": {k: len(v) for k, v in panels.items()} | {"six": len(six)},
              "edit_balance": stats, "dev": {k: len(v) for k, v in dev_rows.items()},
              "failures": failures + dfail, "pairs": rows, "dev_pairs": drows,
              "six": [{"id": worlds.stable(x["case"]["instance"])[:14], "group": x["group"], "instance": x["case"]["instance"],
                       "states": x["case"]["states"], "endpoint": x["case"]["endpoint"]} for x in six],
              "train_spec": train_spec}
    frozen["digest"] = digest({k: v for k, v in frozen.items() if k != "digest"})
    assert not frozen["failures"], frozen["failures"][:3]
    assert all(r["visible_equal"] for r in rows if r["panel"] in ("hp3", "hp6", "unseen", "relabel", "noeffect"))
    assert not any(r["visible_equal"] for r in rows if r["panel"] == "vis")
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    save(DATA / "panel.json", frozen)
    summary = {k: frozen[k] for k in ("fixture", "targets", "achieved", "edit_balance", "dev", "digest")}
    summary["groups"] = {n: len({r["group"] for r in rows if r["panel"] == n}) for n in panels}
    summary["train_groups_excluded"] = len(held_groups)
    summary["seconds"] = round(time.monotonic() - t0, 1)
    save(OUT / "panel-summary.json", summary)
    print(json.dumps(summary, indent=1))




# ================================================================= fit / eval
def hard_pool(spec, n_pairs=3000, n_small=20000):
    """Repair data (training groups only): mined hidden-policy pairs and tiny-subtotal floor cases."""
    from loopqwen.v3 import memory_model as MM
    excluded = frozenset(spec["excluded_groups"])
    out = {1: [], 2: [], 3: []}
    for depth, split in ((2, 1), (3, (1, 2))):
        pairs, _ = M.build_pairs(f"train-hp{depth}", n_pairs, "m1-repair", depth, split, bucket=(0, 100), exclude_groups=excluded)
        for p in pairs:
            if M.group_of(p["b"]) in excluded:
                continue
            out[depth] += [p["a"], p["b"]]
    for T in (1, 2, 3):
        got = 0
        for c in M.stream_cases(f"m1-repair:small:{T}", T):
            if M.group_of(c) in excluded or not any(M.is_total(m) for m in c["instance"]["moves"]):
                continue
            if sum(i["stock"] * i["price"] for i in c["instance"]["items"]) > 12:
                continue
            out[T].append(c)
            got += 1
            if got >= n_small:
                break
    return {T: MM.encode(cs) for T, cs in out.items() if cs}


def train_pool(n_per_depth, spec):
    from loopqwen.v3 import memory_model as MM
    excluded = set(spec["excluded_groups"])
    pools = {}
    for T in spec["depths"]:
        cases = []
        for c in M.stream_cases(f"{spec['seed']}:{T}", T):
            if M.group_of(c) in excluded:
                continue
            cases.append(c)
            if len(cases) >= n_per_depth:
                break
        pools[T] = MM.encode(cases)
    return pools


import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from loopqwen.v3 import evaluate as ev
from loopqwen.v3 import memory_model as MM
from scripts.loopqwen_v3_common import charged

CK = [DATA / "ckpt" / "a"]
PANEL_DIGEST = [None]
SEG, MAX_SEGS, BATCH, LR = 4000, 6, 128, 1e-3


def load_panel():
    return json.load(open(DATA / "panel.json"))


def case_of(row, side):
    return {"family": "ledger", "instance": row[f"instance_{side}"], "states": row[f"states_{side}"]}


def query_value(dec, query):
    return dec["total"] if query == "total" else dec["stock"][:, 0]


def run_pairs(model, rows, noise_seed=7):
    """All conditions for pairs sharing one boundary ``j``. Returns arrays and diagnostics."""
    j = rows[0]["j"]
    A, B = MM.encode([case_of(r, "a") for r in rows]), MM.encode([case_of(r, "b") for r in rows])
    T = A["kind"].shape[1]
    for k in ("kind", "item", "to", "value"):
        assert (A[k][:, j:] == B[k][:, j:]).all(), "suffix inputs differ between pair members"
    q = np.array([r["query"] for r in rows])
    ans_a, ans_b = np.array([r["answer_a"] for r in rows]), np.array([r["answer_b"] for r in rows])

    def prefix(a):
        h = model.start(mx.array(a["stock0"]), mx.array(a["price0"]))
        return MM.rollout(model, h, a, 0, j)[0]

    hA, hB = prefix(A), prefix(B)
    vis = lambda a: model.start(mx.array(a["stock"][:, j - 1]), mx.array(a["price"][:, j - 1]))
    vA, vB = vis(A), vis(B)

    def suffix(h, lo=j, hi=T, **kw):
        return MM.rollout(model, h, A, lo, hi, **kw)[0]

    def answer(h, queries=q):
        d = MM.decode(model, h)
        return np.where(queries == "total", d["total"], d["stock"][:, 0]), d

    out = {}
    norm_a, da = answer(suffix(hA)); norm_b, db = answer(suffix(hB))
    out["normal"] = (norm_a == ans_a, norm_b == ans_b)
    ba, _ = answer(suffix(vA)); bb, _ = answer(suffix(vB))
    out["boundary_reset"] = (ba == ans_a, bb == ans_b)
    pa, _ = answer(suffix(hA, reset_to=vA)); pb, _ = answer(suffix(hB, reset_to=vB))
    out["per_step_reset"] = (pa == ans_a, pb == ans_b)
    sa, _ = answer(hA); sb, _ = answer(hB)
    out["snapshot_only"] = (sa == ans_a, sb == ans_b)
    # exact float32 roundtrip through bytes
    rt = lambda h: mx.array(np.frombuffer(np.array(h.astype(mx.float32)).tobytes(), np.float32).reshape(h.shape).copy())
    fa, fb = suffix(hA), suffix(rt(hA))
    roundtrip = float(mx.max(mx.abs(fa - fb)))
    ra, _ = answer(suffix(rt(hA))); rb, _ = answer(suffix(rt(hB)))
    out["same_state"] = (ra == ans_a, rb == ans_b)
    # directional swap through the literal swap path: A's suffix receives B's serialised state
    xa, dxa = answer(suffix(rt(hB))); xb, dxb = answer(suffix(rt(hA)))
    out["swap_a_gets_b"] = (xa == ans_b, xa == ans_a)          # follows donor, stays own
    out["swap_b_gets_a"] = (xb == ans_a, xb == ans_b)
    rng = np.random.default_rng(noise_seed)
    z = rng.normal(size=hA.shape).astype("float32")
    z *= (np.linalg.norm(np.array(hB - hA), axis=-1, keepdims=True) / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-9))
    na, _ = answer(suffix(hA + mx.array(z)))
    out["noise_matched"] = (na == ans_a, na == ans_b)
    ka, _ = answer(suffix(hA, hi=j + 1)); kb, _ = answer(suffix(hB, hi=j + 1))
    out["depth1"] = (ka == ans_a, kb == ans_b)
    def pol_ok(d, a):
        present = a["poltype"][:, j - 1] > 0
        return (d["poltype"] == a["poltype"][:, j - 1]).all(-1) & ((np.abs(d["polpct"] - a["polpct"][:, j - 1]) * present) < 2.5).all(-1)

    dA, dB = MM.decode(model, hA), MM.decode(model, hB)
    diag = {"boundary_policy_pair_ok_within_2p5": float(np.mean(pol_ok(dA, A) & pol_ok(dB, B))),
            "boundary_policy_pair_distinguished": float(np.mean((np.abs(dA["polpct"] - dB["polpct"]).max(-1) > 2.5) | (dA["poltype"] != dB["poltype"]).any(-1))),
            "boundary_total_equal_visible_pairs": float(np.mean(dA["total"] == dB["total"])),
            "roundtrip_max_abs": roundtrip,
            "swap_invariant_stock": float(np.mean(((dxa["stock"] == A["stock"][:, -1]).all(-1)))),
            "swap_invariant_price": float(np.mean(((dxa["price"] == A["price"][:, -1]).all(-1)))),
            "boundary_policy_types_exact": float(np.mean((MM.decode(model, hA)["poltype"] == A["poltype"][:, j - 1]).all(-1))),
            "boundary_policy_pct_mae": float(np.mean(np.abs(MM.decode(model, hA)["polpct"] - A["polpct"][:, j - 1])[A["poltype"][:, j - 1] > 0]))}
    return out, diag, (hA, hB, A, B, j)


def pair_metrics(rows, panel):
    """Group-bootstrap metrics for one panel (all rows, any mix of j)."""
    by_j = {}
    for r in rows:
        by_j.setdefault(r["j"], []).append(r)
    recs = []
    diags = []
    for j, rs in by_j.items():
        out, diag, _ = run_pairs(MODEL[0], rs)
        diags.append((len(rs), diag))
        for i, r in enumerate(rs):
            rec = {"pair": r["pair"], "group": r["group"], "edit": r["edit"], "j": j}
            for k, (a, b) in out.items():
                rec[k + "_a"], rec[k + "_b"] = bool(a[i]), bool(b[i])
            recs.append(rec)
    groups = [r["group"] for r in recs]
    both = lambda k: np.array([r[k + "_a"] and r[k + "_b"] for r in recs], float)
    m = {"n": len(recs), "groups": len(set(groups))}
    for k in ("normal", "boundary_reset", "per_step_reset", "snapshot_only", "same_state", "depth1", "noise_matched"):
        m[k + "_pair_success"] = float(both(k).mean())
    m["normal_minus_boundary_reset"] = ev.paired_bootstrap(both("normal"), both("boundary_reset"), groups, 10000, 31027)
    m["normal_minus_depth1"] = ev.paired_bootstrap(both("normal"), both("depth1"), groups, 10000, 31027)
    m["swap_follows_donor"] = {"a_gets_b": float(np.mean([r["swap_a_gets_b_a"] for r in recs])), "b_gets_a": float(np.mean([r["swap_b_gets_a_a"] for r in recs]))}
    m["swap_stays_own"] = {"a_gets_b": float(np.mean([r["swap_a_gets_b_b"] for r in recs])), "b_gets_a": float(np.mean([r["swap_b_gets_a_b"] for r in recs]))}
    m["noise_follows_donor"] = float(np.mean([r["noise_matched_b"] for r in recs]))
    m["single_member_accuracy"] = {"normal": float(np.mean([r["normal_a"] for r in recs] + [r["normal_b"] for r in recs])),
                                   "boundary_reset": float(np.mean([r["boundary_reset_a"] for r in recs] + [r["boundary_reset_b"] for r in recs]))}
    tot = sum(n for n, _ in diags)
    m["diagnostics"] = {k: float(sum(n * d[k] for n, d in diags) / tot) for k in diags[0][1]}
    by_edit = {}
    for e in sorted({r["edit"] for r in recs}):
        by_edit[e] = float(np.mean([r["normal_a"] and r["normal_b"] for r in recs if r["edit"] == e]))
    m["normal_pair_success_by_edit"] = by_edit
    return m, recs


MODEL = [None]


def six_metrics(model, six):
    cases = [{"family": "ledger", "instance": x["instance"], "states": x["states"]} for x in six]
    a = MM.encode(cases)
    T = a["kind"].shape[1]
    h = model.start(mx.array(a["stock0"]), mx.array(a["price0"]))
    _, trail = MM.rollout(model, h, a, 0, T)
    groups = [x["group"] for x in six]
    steps, first_fail, per_field = [], {}, {}
    ok_all = []
    for t, ht in enumerate(trail):
        d = MM.decode(model, ht)
        s_ok = (d["stock"] == a["stock"][:, t]).all(-1)
        p_ok = (d["price"] == a["price"][:, t]).all(-1)
        t_ok = d["total"] == a["total"][:, t]
        full = s_ok & p_ok & t_ok
        ok_all.append(full)
        steps.append({"step": t + 1, "complete_state": float(full.mean()), "stock": float(s_ok.mean()), "price": float(p_ok.mean()),
                      "total_exact": float(t_ok.mean()), "total_mae": float(np.abs(d["total"] - a["total"][:, t]).mean()),
                      "subtotal_exact": float((d["sub"] == a["sub"][:, t]).mean())})
    ok_all = np.stack(ok_all, 1)
    for i in range(len(cases)):
        bad = np.where(~ok_all[i])[0]
        if len(bad):
            kind = clean_kind(a["kind"][i, bad[0]])
            first_fail[kind] = first_fail.get(kind, 0) + 1
    return {"n": len(cases), "groups": len(set(groups)), "by_step": steps, "first_failing_operation": first_fail,
            "complete_state_final": float(ok_all[:, -1].mean()),
            "ci": ev.paired_bootstrap(ok_all[:, -1].astype(float), np.zeros(len(cases)), groups, 10000, 31027)}


def clean_kind(i):
    from loopqwen.v3 import clean
    return clean.KINDS[int(i)]


def save_ckpt(model, opt, step, seg):
    from loopqwen.io import save as jsave
    CKPT = CK[0]
    gen = CKPT / f"gen-{step:06d}"
    gen.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(gen / "model.safetensors"), dict(tree_flatten(model.parameters())))
    mx.save_safetensors(str(gen / "optimizer.safetensors"), dict(tree_flatten(opt.state)))
    jsave(gen / "state.json", {"step": step, "segment": seg, "panel_digest": PANEL_DIGEST[0], "arm": CK[0].name})
    jsave(CKPT / "latest.json", {"directory": gen.name})
    gens = sorted(p for p in CKPT.glob("gen-*") if (p / "state.json").is_file())
    import shutil
    for old in gens[:-2]:
        shutil.rmtree(old)


def dev_success(model, panel):
    MODEL[0] = model
    m, _ = pair_metrics(panel["dev_pairs"] and [r for r in panel["dev_pairs"] if r["panel"] == "dev_hp3"], "dev_hp3")
    return m["normal_pair_success"] if "normal_pair_success" in m else m["normal_pair_success"]


def fit(args):
    CK[0] = DATA / "ckpt" / args.tag
    panel = load_panel()
    PANEL_DIGEST[0] = panel["digest"]
    assert panel["digest"] == json.load(open(OUT / "panel-summary.json"))["digest"], "panel digest changed"
    t0 = time.monotonic()
    pools = train_pool(args.pool, panel["train_spec"])
    args.hard_pool = hard_pool(panel["train_spec"]) if args.repair else None
    if args.hard_pool:
        print({T: len(v["kind"]) for T, v in args.hard_pool.items()}, flush=True)
    cpu_seconds = round(time.monotonic() - t0, 1)
    with charged("mechanism", f"v3/memory-fit-{args.tag}") as guard:
        assert mx.default_device() == mx.gpu, mx.default_device()
        mx.random.seed(3101)
        model = MM.Executor()
        MODEL[0] = model
        opt = optim.Adam(learning_rate=LR)
        vg = nn.value_and_grad(model, lambda m, a: MM.loss_fn(m, a, args.noise))
        rng = np.random.default_rng(3101)
        step, history = 0, []
        hard = args.hard_pool
        dev3 = [r for r in panel["dev_pairs"] if r["panel"] == "dev_hp3"]
        for seg in range(MAX_SEGS):
            for _ in range(SEG):
                T = int(rng.integers(1, 4))
                idx = rng.integers(0, len(pools[T]["kind"]), size=BATCH)
                batch = MM.take(pools[T], idx)
                if hard and T in hard:
                    hi = rng.integers(0, len(hard[T]["kind"]), size=BATCH // 2)
                    mix = MM.take(hard[T], hi)
                    batch = {k: np.concatenate([batch[k][: BATCH // 2], mix[k]]) for k in batch}
                l, g = vg(model, batch)
                g, _ = optim.clip_grad_norm(g, 1.0)
                opt.update(model, g)
                mx.eval(model.parameters(), opt.state)
                step += 1
            guard()
            m, _ = pair_metrics(dev3, "dev_hp3")
            history.append({"step": step, "loss": float(l), "dev_hp3_pair_success": m["normal_pair_success"],
                            "dev_boundary_reset": m["boundary_reset_pair_success"],
                            "dev_single_member": m["single_member_accuracy"]["normal"]})
            print(history[-1], flush=True)
            save_ckpt(model, opt, step, seg)
            if m["normal_pair_success"] >= 0.60:
                break
        receipt = {"device": str(mx.default_device()), "history": history, "steps": step, "pool_per_depth": args.pool,
                   "noise": args.noise, "repair": args.repair, "cpu_data_seconds": cpu_seconds, "panel_digest": panel["digest"],
                   "peak_memory_gib": round(mx.get_peak_memory() / 2**30, 3)}
    save(OUT / f"fit-{args.tag}.json", receipt)


def restore_model():
    from loopqwen.io import read
    tag_dir = CK[0]
    gen = tag_dir / read(tag_dir / "latest.json")["directory"]
    st = read(gen / "state.json")
    if st.get("panel_digest") not in (None, PANEL_DIGEST[0]) or st.get("arm") != tag_dir.name:
        raise RuntimeError("checkpoint is bound to a different arm or panel")
    model = MM.Executor()
    model.load_weights(list(mx.load(str(gen / "model.safetensors")).items()))
    return model, gen


def worked(model, rows, n=4):
    out = []
    for r in rows[:n]:
        j = r["j"]
        recs = {}
        for side in ("a", "b"):
            a = MM.encode([case_of(r, side)])
            h = model.start(mx.array(a["stock0"]), mx.array(a["price0"]))
            _, trail = MM.rollout(model, h, a, 0, a["kind"].shape[1])
            recs[side] = [{k: np.asarray(v).tolist() for k, v in MM.decode(model, x).items()} for x in trail]
        out.append({"pair": r["pair"], "panel": r["panel"], "j": j, "edit": r["edit"], "query": r["query"],
                    "ops_a": r["instance_a"]["moves"], "ops_b": r["instance_b"]["moves"],
                    "reference_states_a": r["states_a"], "reference_states_b": r["states_b"],
                    "model_decoded_a": recs["a"], "model_decoded_b": recs["b"],
                    "answers": [r["answer_a"], r["answer_b"]]})
    return out


def evaluate(args):
    CK[0] = DATA / "ckpt" / args.tag
    panel = load_panel()
    PANEL_DIGEST[0] = panel["digest"]
    assert panel["digest"] == json.load(open(OUT / "panel-summary.json"))["digest"], "panel digest changed"
    with charged("mechanism", f"v3/memory-eval-{args.tag}") as guard:
        assert mx.default_device() == mx.gpu
        model, gen = restore_model()
        MODEL[0] = model
        result = {"device": str(mx.default_device()), "checkpoint": gen.name, "panel_digest": panel["digest"], "panels": {}}
        for name in ("hp3", "hp6", "vis", "noeffect", "unseen", "relabel"):
            rows = [r for r in panel["pairs"] if r["panel"] == name]
            m, recs = pair_metrics(rows, name)
            result["panels"][name] = m
            with (OUT / f"pairs-{args.tag}-{name}.jsonl").open("w") as fh:
                for r in recs:
                    fh.write(json.dumps(r) + "\n")
            guard()
        result["six"] = six_metrics(model, panel["six"])
        result["worked_pairs"] = worked(model, [r for r in panel["pairs"] if r["panel"] == "hp3"], 3) + \
            worked(model, [r for r in panel["pairs"] if r["panel"] == "hp6"], 3)
        h3, h6, six = result["panels"]["hp3"], result["panels"]["hp6"], result["six"]
        def claim(m):
            return {"pair_success_ge_60": m["normal_pair_success"] >= 0.60,
                    "beats_boundary_reset_lb_pos": m["normal_minus_boundary_reset"]["lo"] > 0,
                    "swap_dirs_ge_60": min(m["swap_follows_donor"].values()) >= 0.60}
        result["memory_claim"] = {"hp3": claim(h3), "hp6": claim(h6)}
        result["memory_claim"]["holds_hp3"] = all(result["memory_claim"]["hp3"].values())
        result["memory_claim"]["holds_hp6"] = all(result["memory_claim"]["hp6"].values())
        result["advance_to_language"] = bool(result["memory_claim"]["holds_hp3"] and result["memory_claim"]["holds_hp6"]
                                             and h6["normal_minus_depth1"]["lo"] > 0 and six["complete_state_final"] >= 0.50)
    save(OUT / f"eval-{args.tag}.json", safe(result))
    for n, m in result["panels"].items():
        print(n, "n", m["n"], "pair", round(m["normal_pair_success"], 3), "bnd-reset", round(m["boundary_reset_pair_success"], 3),
              "snap", round(m["snapshot_only_pair_success"], 3), "diff LB", round(m["normal_minus_boundary_reset"]["lo"], 3),
              "swap", {k: round(v, 3) for k, v in m["swap_follows_donor"].items()}, "single", round(m["single_member_accuracy"]["normal"], 3))
    print("six complete final", round(result["six"]["complete_state_final"], 3), "first-fail", result["six"]["first_failing_operation"])
    print(result["memory_claim"], "advance", result["advance_to_language"])


def safe(x):
    if isinstance(x, dict):
        return {str(k): safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [safe(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else float(x)
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    return x


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    f = sub.add_parser("fit")
    f.add_argument("--tag", default="a")
    f.add_argument("--pool", type=int, default=60000)
    f.add_argument("--noise", type=float, default=0.1)
    f.add_argument("--repair", action="store_true")
    e = sub.add_parser("eval")
    e.add_argument("--tag", default="a")
    args = parser.parse_args()
    {"build": build, "fit": fit, "eval": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
