"""A4.3 / A4.4: clean-interface execution and counterfactual state handoff."""

from __future__ import annotations

import argparse
import json
import random
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from loopqwen.io import save
from loopqwen.v3 import clean, corpus, diagset, worlds
from loopqwen.v3 import evaluate as ev
from scripts.loopqwen_v3_common import REPORT, charged

OUT = REPORT / "diag" / "exec"
STEP1 = {"routing": 0.80, "ledger": 0.50}
SIX = 0.50
SEG, SEGS = 1500, 4


def gen(family, n, T, seed, bucket_ok, banned, share=1.0, exclude=frozenset(), pool=None):
    worlds.MAX_TRANSITIONS = max(worlds.MAX_TRANSITIONS, T)
    out = []
    for c in worlds.generate(family, pool or int(n / share * 1.4) + 40, seed=seed, transitions=T,
                             templates=corpus.TRAIN_TEMPLATES[family]):
        g = corpus.structural_group(c)
        if g in banned or c["lineage"] in exclude or not bucket_ok(corpus.bucket(g)):
            continue
        c["group"] = g
        out.append(c)
        if len(out) >= n:
            break
    if len(out) < n:
        raise RuntimeError(f"{family} T={T}: {len(out)} of {n}")
    return out


def index(b, idx):
    out = {}
    for k, v in b.items():
        if k == "ops":
            out[k] = [{kk: vv[idx] for kk, vv in o.items()} if isinstance(o, dict) else o[idx] for o in v]
        else:
            out[k] = v[idx]
    return out


def make_model(family):
    return clean.Routing() if family == "routing" else clean.Ledger()


def predict_all(model, cases, mode="normal"):
    b, y = clean.tensorize(cases)
    h0 = model.start(b)
    _, trail = clean.rollout(model, h0, b, mode=mode)
    preds = [clean.decode(model, h) for h in trail]
    mx.eval(h0)
    return preds, y, b, h0


def stack(preds):
    keys = preds[0].keys()
    return {k: np.stack([p[k] for p in preds], 1) for k in keys}


def accuracy(family, cases, mode="normal"):
    preds, y, *_ = predict_all(model_ref[0], cases, mode)
    st = stack(preds)
    ok, _ = clean.full_state_ok(family, st, y)
    return ok


model_ref = [None]


def train(family, pools, dev, log):
    model = make_model(family)
    model_ref[0] = model
    opt = optim.Adam(learning_rate=1e-3)
    tens = {T: clean.tensorize(c) for T, c in pools.items()}
    vg = nn.value_and_grad(model, lambda m, b, y: clean.loss_fn(m, b, y))
    rng = np.random.default_rng(3101)
    history = []
    step = 0
    for seg in range(SEGS):
        for _ in range(SEG):
            T = int(rng.integers(1, 4))
            b, y = tens[T]
            idx = mx.array(rng.integers(0, len(pools[T]), size=64))
            bb = index(b, idx)
            yy = {k: v[np.array(idx)] for k, v in y.items()}
            l, g = vg(model, bb, yy)
            g, _ = optim.clip_grad_norm(g, 1.0)
            opt.update(model, g)
            mx.eval(model.parameters(), opt.state)
            step += 1
        # development check: step one on 1-3 step cases, and six steps
        d1 = accuracy_step(family, dev["small"], 0)
        d6 = accuracy(family, dev["six"])[:, -1] if False else final_acc(family, dev["six"])
        history.append({"step": step, "loss": float(l), "dev_step1": float(d1), "dev_six_final": float(d6)})
        log(history[-1])
        if d1 >= STEP1[family] and d6 >= SIX:
            break
    return model, history


def accuracy_step(family, cases, t):
    preds, y, *_ = predict_all(model_ref[0], cases)
    ok, _ = clean.full_state_ok(family, preds[t], {k: v for k, v in y.items()}, t)
    return ok.mean()


def final_acc(family, cases):
    preds, y, *_ = predict_all(model_ref[0], cases)
    ok, _ = clean.full_state_ok(family, preds[-1], y, len(preds) - 1)
    return ok.mean()


def per_step(family, model, cases, mode="normal"):
    model_ref[0] = model
    preds, y, *_ = predict_all(model, cases, mode)
    rows = []
    for t in range(len(preds)):
        ok, fields = clean.full_state_ok(family, preds[t], y, t)
        rows.append((ok, fields))
    return preds, y, rows


def copy_control(family, cases):
    """Identity: the typed starting state is predicted at every step."""
    s = clean.start_state_fields(cases)
    T = len(cases[0]["instance"]["moves"])
    rows = []
    _, y = clean.tensorize(cases)
    for t in range(T):
        pred = {k: v for k, v in s.items()}
        ok, _ = clean.full_state_ok(family, pred, y, t)
        rows.append(ok)
    return rows


def boot(a, b, groups):
    return ev.paired_bootstrap(a.astype(float), b.astype(float), groups, 2000, 31027)


def order_permuted(cases, rng, family):
    out = []
    for c in cases:
        for _ in range(60):
            moves = list(c["instance"]["moves"])
            rng.shuffle(moves)
            if moves == c["instance"]["moves"]:
                continue
            inst = {**c["instance"], "moves": moves}
            r = worlds.cross(inst)
            if r["ok"] and r["states"][-1] != c["states"][-1]:
                out.append({**c, "instance": inst, "states": r["states"], "endpoint": r["endpoint"],
                            "lineage": worlds.lineage_of(inst)})
                break
    return out


def later_query_mask(family, cases, j=3):
    """Cases whose final answer depends on an item/edge first used after step ``j``."""
    out = []
    for c in cases:
        m = c["instance"]["moves"]
        if family == "ledger":
            early = {x.get("item") for x in m[:j]} | {x.get("to") for x in m[:j]}
            late = {x.get("item") for x in m[j:] if "item" in x}
            out.append(bool(late - early))
        else:
            edges = {(e["from"], e["on"]): e["to"] for e in c["instance"]["edges"]}
            node, used_early, used_late = c["instance"]["start"], set(), set()
            for t, leg in enumerate(m):
                (used_early if t < j else used_late).add((node, leg))
                node = edges[node, leg]
            out.append(bool(used_late - used_early))
    return np.array(out)


# ------------------------------------------------------------------ handoff
def handoff(family, model, cases, dev_cases, rng_seed=31027, j=3):
    model_ref[0] = model
    rng = random.Random(rng_seed)

    def prepare(pool, want):
        out = []
        for c in pool:
            twin = corpus.edit_prefix(c, j, rng)
            if twin is None:
                continue
            out.append((c, twin[0]))
            if len(out) >= want:
                break
        return out

    def run(pairs, interventions):
        own = [p[0] for p in pairs]
        don = [p[1] for p in pairs]
        res = {}
        bo, yo = clean.tensorize(own)
        bd, yd = clean.tensorize(don)
        ho, hd = model.start(bo), model.start(bd)
        # prefix episodes: typed start + first j operations only
        _, tro = clean.rollout(model, ho, {**bo, "ops": bo["ops"][:j]})
        _, trd = clean.rollout(model, hd, {**bd, "ops": bd["ops"][:j]})
        so, sd = tro[-1], trd[-1]
        so_b = np.array(so.astype(mx.float32)); sd_b = np.array(sd.astype(mx.float32))
        # --- boundary: serialise. The resumed episode sees only the bytes and the suffix.
        so_r = mx.array(np.frombuffer(so_b.tobytes(), np.float32).reshape(so_b.shape).copy())
        sd_r = mx.array(np.frombuffer(sd_b.tobytes(), np.float32).reshape(sd_b.shape).copy())
        suffix = {k: v for k, v in bo.items() if k != "ops"}
        suffix["ops"] = bo["ops"][j:]
        for name, state in interventions(so_r, sd_r).items():
            h, trail = clean.rollout(model, state, suffix)
            res[name] = clean.decode(model, h)
        return res, yo, yd, so_r, sd_r, bo, suffix

    def final_gold(y, family):
        return {k: v[:, -1] for k, v in y.items()}

    # ---- slot mapping chosen on separate development cases
    dev_pairs = prepare(dev_cases, 60)
    slot_gain = np.zeros(clean.SLOTS)
    for s in range(clean.SLOTS):
        def only(so, sd, s=s):
            mix = mx.concatenate([sd[:, s * clean.SLOT_DIM:(s + 1) * clean.SLOT_DIM] if k == s else so[:, k * clean.SLOT_DIM:(k + 1) * clean.SLOT_DIM]
                                  for k in range(clean.SLOTS)], -1)
            return {"p": mix}
        res, yo, yd, *_ = run(dev_pairs, only)
        gd, go = final_gold(yd, family), final_gold(yo, family)
        slot_gain[s] = follow_rate(family, res["p"], gd, go)["changed_follow_donor"]
    order = np.argsort(slot_gain)
    top, bottom = [int(i) for i in order[-2:]], [int(i) for i in order[:2]]

    pairs = prepare(cases, 100)
    rngn = np.random.default_rng(7)

    def patch(so, sd, slots):
        parts = [sd[:, k * clean.SLOT_DIM:(k + 1) * clean.SLOT_DIM] if k in slots else so[:, k * clean.SLOT_DIM:(k + 1) * clean.SLOT_DIM]
                 for k in range(clean.SLOTS)]
        return mx.concatenate(parts, -1)

    def interventions(so, sd):
        part = patch(so, sd, top)
        disp = float(mx.sqrt(mx.sum((part - so) ** 2)))
        z = rngn.normal(size=so.shape).astype("float32")
        z *= disp / max(float(np.linalg.norm(z)), 1e-9)
        return {"restore": so, "reset": mx.zeros_like(so), "same_state": mx.array(np.array(so)), "swap": sd,
                "partial_top": part, "partial_bottom": patch(so, sd, bottom), "noise_matched": so + mx.array(z)}

    res, yo, yd, so, sd, bo, suffix = run(pairs, interventions)
    go, gd = final_gold(yo, family), final_gold(yd, family)
    out = {"n": len(pairs), "slots_top": top, "slots_bottom": bottom, "slot_gain_dev": slot_gain.tolist(),
           "groups": len({c["group"] for c, _ in pairs}), "cond": {}}
    per_case = {}
    for name, pred in res.items():
        own_ok, own_f = clean.full_state_ok(family, pred, go)
        don_ok, don_f = clean.full_state_ok(family, pred, gd)
        out["cond"][name] = {"own_full": float(own_ok.mean()), "donor_full": float(don_ok.mean()),
                             **follow_rate(family, pred, gd, go),
                             "own_fields": {k: float(v.mean()) for k, v in own_f.items()}}
        per_case[name] = {"own_ok": own_ok.tolist(), "donor_ok": don_ok.tolist()}
    groups = [c["group"] for c, _ in pairs]
    out["restore_vs_reset"] = boot(np.array(per_case["restore"]["own_ok"]), np.array(per_case["reset"]["own_ok"]), groups)
    for ctl in ("same_state", "partial_bottom", "noise_matched"):
        out[f"swap_follow_vs_{ctl}"] = boot(np.array(per_case["swap"]["donor_ok"]), np.array(per_case[ctl]["donor_ok"]), groups)
        out[f"partial_top_follow_vs_{ctl}"] = boot(np.array(per_case["partial_top"]["donor_ok"]), np.array(per_case[ctl]["donor_ok"]), groups)
    out["state_sufficiency"] = bool(out["restore_vs_reset"]["lo"] > 0 and out["cond"]["restore"]["own_full"] >= 0.60)
    # ---- worked example: fields at every step, own vs swapped
    c, twin = pairs[0]
    one_b, one_y = clean.tensorize([c]); two_b, _ = clean.tensorize([twin])
    h = model.start(one_b); _, tr = clean.rollout(model, h, one_b)
    hd2 = model.start(two_b); _, trd = clean.rollout(model, hd2, {**two_b, "ops": two_b["ops"][:j]})
    sw_h, sw_tr = clean.rollout(model, trd[-1], {**{k: v for k, v in one_b.items() if k != "ops"}, "ops": one_b["ops"][j:]})
    out["worked_example"] = {
        "family": family, "prefix_edit": "donor differs in one prefix fact (see donor instance)",
        "own_instance": c["instance"], "donor_instance": twin["instance"],
        "own_gold_states": c["states"], "donor_gold_states": twin["states"],
        "restore_predicted_each_step": [to_py(clean.decode(model, x)) for x in tr],
        "swap_predicted_suffix_steps": [to_py(clean.decode(model, x)) for x in sw_tr],
        "boundary_after_step": j}
    return out, per_case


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


def to_py(d):
    return {k: np.asarray(v).tolist() for k, v in d.items()}


def follow_rate(family, pred, gd, go):
    """Among fields where the donor's and own outcomes differ: follow donor. Where equal: preserved."""
    cf, pf = [], []
    for f in gd:
        g_d, g_o, p = np.asarray(gd[f]), np.asarray(go[f]), np.asarray(pred[f])
        if f == "total":
            p, g_d, g_o = np.rint(p), np.rint(g_d), np.rint(g_o)
        differ = (g_d != g_o)
        if g_d.ndim == 2:
            same = ~differ
            cf.append(((p == g_d) & differ).sum() / max(differ.sum(), 1))
            pf.append(((p == g_o) & same).sum() / max(same.sum(), 1))
        else:
            cf.append(((p == g_d)[differ]).mean() if differ.any() else np.nan)
            pf.append(((p == g_o)[~differ]).mean() if (~differ).any() else np.nan)
    return {"changed_follow_donor": float(np.nanmean(cf)), "unchanged_preserved": float(np.nanmean(pf))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="d1")
    parser.add_argument("--families", default="routing,ledger")
    args = parser.parse_args()
    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    banned, _ = diagset.prior_groups_and_effective()
    receipt = {"segments": SEG, "max_segments": SEGS, "criteria": {"step1": STEP1, "six": SIX}}
    with charged("mechanism", f"v3/diag-exec-{args.tag}") as guard:
        assert mx.default_device() == mx.gpu
        receipt["device"] = str(mx.default_device())
        for family in args.families.split(","):
            t0 = time.monotonic()
            seed = f"d1-exec-{family}"
            pools = {T: gen(family, 2200, T, f"{seed}-train", lambda b: b < 70, frozenset(), 0.7) for T in (1, 2, 3)}
            seen = {c["lineage"] for v in pools.values() for c in v}
            dev = {"small": gen(family, 80, 3, f"{seed}-dev", lambda b: True, frozenset(), 1.0, seen),
                   "six": gen(family, 120, 6, f"{seed}-dev6", lambda b: 70 <= b < 82, banned, 0.12)}
            test6 = gen(family, 300, 6, f"{seed}-test6", lambda b: b >= 82, banned, 0.18)
            stress = {T: gen(family, 100, T, f"{seed}-test{T}", lambda b: b >= 82, banned, 0.18) for T in (7, 8)}
            guard()
            log = []
            model, history = train(family, pools, dev, log.append)
            model_ref[0] = model
            guard()
            res = {"history": history, "train_seconds": round(time.monotonic() - t0, 1)}
            groups = [c["group"] for c in test6]
            normal = per_step(family, model, test6)
            reset = per_step(family, model, test6, "reset")
            cp = copy_control(family, test6)
            res["six_step"] = {
                "complete_state_by_step": [float(r[0].mean()) for r in normal[2]],
                "reset_by_step": [float(r[0].mean()) for r in reset[2]],
                "copy_by_step": [float(r.mean()) for r in cp],
                "per_field_by_step": [{k: float(np.mean(v)) for k, v in r[1].items()} for r in normal[2]],
                "reference_ceiling": 1.0, "groups": len(set(groups)), "n": len(test6)}
            res["retained_state_advantage_step6"] = boot(normal[2][-1][0], reset[2][-1][0], groups)
            res["normal_vs_copy_step6"] = boot(normal[2][-1][0], cp[-1], groups)
            if family == "ledger":
                tot_err = np.abs(normal[0][-1]["total"] - normal[1]["total"][:, -1])
                res["total_mae_step6"] = float(tot_err.mean())
                res["total_exact_step6"] = float((np.rint(normal[0][-1]["total"]) == normal[1]["total"][:, -1]).mean())
                res["total_mae_by_step"] = [float(np.abs(p["total"] - normal[1]["total"][:, t]).mean()) for t, p in enumerate(normal[0])]
            res["step_one"] = float(normal[2][0][0].mean())
            lq = later_query_mask(family, test6)
            res["later_query"] = {"n": int(lq.sum()), "complete_step6": float(normal[2][-1][0][lq].mean()) if lq.any() else None,
                                  "other": float(normal[2][-1][0][~lq].mean()) if (~lq).any() else None}
            perm = order_permuted(test6[:150], random.Random(5), family)
            if perm:
                res["order_permuted"] = {"n": len(perm), "complete_step6": float(per_step(family, model, perm)[2][-1][0].mean())}
            res["stress"] = {}
            for T, cs in stress.items():
                r = per_step(family, model, cs)
                res["stress"][T] = {"complete_by_step": [float(x[0].mean()) for x in r[2]],
                                    "reset_final": float(per_step(family, model, cs, "reset")[2][-1][0].mean())}
            guard()
            hand, per_case = handoff(family, model, test6, dev["six"])
            res["handoff"] = hand
            pooled_ok = float(normal[2][-1][0].mean())
            res["criteria"] = {"step1_ok": res["step_one"] >= STEP1[family], "six_ok": pooled_ok >= SIX,
                               "retained_adv_ok": res["retained_state_advantage_step6"]["lo"] > 0}
            receipt[family] = res
            with (out / f"cases-{family}.jsonl").open("w") as fh:
                for i, c in enumerate(test6):
                    fh.write(json.dumps({"i": i, "group": c["group"], "gold": {k: np.asarray(v[i]).tolist() for k, v in normal[1].items()},
                                         "pred": [to_py({k: v[i:i+1] for k, v in p.items()}) for p in normal[0]],
                                         "reset": [to_py({k: v[i:i+1] for k, v in p.items()}) for p in reset[0]]}) + "\n")
            with (out / f"handoff-{family}.json").open("w") as fh:
                json.dump(safe(per_case), fh)
        receipt["peak_memory_gib"] = round(mx.get_peak_memory() / 2**30, 3)
    save(out / "summary.json", safe(receipt))
    for fam in args.families.split(","):
        r = receipt[fam]
        print(fam, "step1", round(r["step_one"], 3), "six", [round(x, 3) for x in r["six_step"]["complete_state_by_step"]],
              "reset", [round(x, 3) for x in r["six_step"]["reset_by_step"]], r["criteria"])
        print("  handoff", {k: (round(v["own_full"], 3), round(v["donor_full"], 3)) for k, v in r["handoff"]["cond"].items()})


if __name__ == "__main__":
    main()
