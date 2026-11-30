"""A5: ablated transition repair, selected on development cases, read once on fresh cases."""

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
from loopqwen.v3 import clean, diagset
from scripts.loopqwen_v3_common import REPORT, charged
from scripts.loopqwen_v3_exec import (SIX, STEP1, boot, copy_control, gen, handoff, index, later_query_mask,
                                      model_ref, order_permuted, per_step, safe, to_py)

OUT = REPORT / "diag" / "repair"
STEPS = 4500
GRID = {
    "routing": [("base", {}), ("noise0.1", {"noise": 0.1}), ("noise0.3", {"noise": 0.3}),
                ("ln+noise0.1", {"noise": 0.1, "norm_out": True}), ("ln+noise0.3", {"noise": 0.3, "norm_out": True})],
    "ledger": [("base", {}), ("digits", {"digits": True}), ("digits+noise0.1", {"digits": True, "noise": 0.1}),
               ("digits+noise0.3", {"digits": True, "noise": 0.3}),
               ("digits+ln+noise0.1", {"digits": True, "noise": 0.1, "norm_out": True})],
}


def build(family, cfg):
    kw = {k: v for k, v in cfg.items() if k != "noise"}
    return clean.Routing(**kw) if family == "routing" else clean.Ledger(**kw)


def fit(family, cfg, pools, seed=3101):
    mx.random.seed(seed)
    model = build(family, cfg)
    opt = optim.Adam(learning_rate=1e-3)
    tens = {T: clean.tensorize(c) for T, c in pools.items()}
    noise = cfg.get("noise", 0.0)
    vg = nn.value_and_grad(model, lambda m, b, y: clean.loss_fn(m, b, y, noise=noise))
    rng = np.random.default_rng(seed)
    for _ in range(STEPS):
        T = int(rng.integers(1, 4))
        b, y = tens[T]
        idx = mx.array(rng.integers(0, len(pools[T]), size=64))
        l, g = vg(model, index(b, idx), {k: v[np.array(idx)] for k, v in y.items()})
        g, _ = optim.clip_grad_norm(g, 1.0)
        opt.update(model, g)
        mx.eval(model.parameters(), opt.state)
    return model, float(l)


def dev_scores(family, model, dev):
    s = per_step(family, model, dev["six"])[2]
    return {"six_by_step": [float(r[0].mean()) for r in s], "six_final": float(s[-1][0].mean()),
            "step1_small": float(per_step(family, model, dev["small"])[2][0][0].mean())}


def evaluate(family, model, test6, stress, handoff_pool, dev_six):
    groups = [c["group"] for c in test6]
    normal, reset = per_step(family, model, test6), per_step(family, model, test6, "reset")
    cp = copy_control(family, test6)
    res = {"complete_by_step": [float(r[0].mean()) for r in normal[2]],
           "reset_by_step": [float(r[0].mean()) for r in reset[2]], "copy_by_step": [float(r.mean()) for r in cp],
           "per_field_by_step": [{k: float(np.mean(v)) for k, v in r[1].items()} for r in normal[2]],
           "step_one": float(normal[2][0][0].mean()), "n": len(test6), "groups": len(set(groups))}
    res["retained_state_advantage_step6"] = boot(normal[2][-1][0], reset[2][-1][0], groups)
    res["normal_vs_copy_step6"] = boot(normal[2][-1][0], cp[-1], groups)
    if family == "ledger":
        res["total_mae_by_step"] = [float(np.abs(p["total"] - normal[1]["total"][:, t]).mean()) for t, p in enumerate(normal[0])]
        res["total_exact_by_step"] = [float((np.rint(p["total"]) == normal[1]["total"][:, t]).mean()) for t, p in enumerate(normal[0])]
    lq = later_query_mask(family, test6)
    res["later_query"] = {"n": int(lq.sum()), "late": float(normal[2][-1][0][lq].mean()) if lq.any() else None,
                          "other": float(normal[2][-1][0][~lq].mean()) if (~lq).any() else None}
    perm = order_permuted(test6[:150], random.Random(5), family)
    res["order_permuted"] = {"n": len(perm), "complete_step6": float(per_step(family, model, perm)[2][-1][0].mean()) if perm else None}
    res["stress"] = {T: {"complete_by_step": [float(x[0].mean()) for x in per_step(family, model, cs)[2]]} for T, cs in stress.items()}
    res["criteria"] = {"step1_ok": res["step_one"] >= STEP1[family], "six_ok": res["complete_by_step"][-1] >= SIX,
                       "retained_adv_ok": res["retained_state_advantage_step6"]["lo"] > 0}
    res["handoff"], per_case = handoff(family, model, handoff_pool, dev_six)
    return res, per_case, (normal, reset)


def exploratory(args):
    """Post-hoc, development cases only: does the verified starting total fix step one?"""
    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    with charged("mechanism", f"v3/repair-explore-{args.tag}") as guard:
        family, seed = "ledger", "d1-exec-ledger"
        banned, _ = diagset.prior_groups_and_effective()
        pools = {T: gen(family, 2200, T, f"{seed}-train", lambda b: b < 70, frozenset(), 0.7) for T in (1, 2, 3)}
        seen = {c["lineage"] for v in pools.values() for c in v}
        dev = {"small": gen(family, 80, 3, f"{seed}-dev", lambda b: True, frozenset(), 1.0, seen),
               "six": gen(family, 120, 6, f"{seed}-dev6", lambda b: 70 <= b < 82, banned, 0.12)}
        res = {}
        for name, cfg in (("total0", {"total0": True}), ("total0+noise0.3", {"total0": True, "noise": 0.3})):
            model, last = fit(family, cfg, pools)
            s = per_step(family, model, dev["six"])
            res[name] = {"cfg": cfg, "final_loss": last, **dev_scores(family, model, dev),
                         "total_exact_by_step": [float((np.rint(p["total"]) == s[1]["total"][:, t]).mean()) for t, p in enumerate(s[0])],
                         "per_field_by_step": [{k: float(np.mean(v)) for k, v in r[1].items()} for r in s[2]]}
            guard()
        save(out / "exploratory.json", safe({"label": "post-hoc, development cases only", "results": res}))
        for k, v in res.items():
            print(k, "dev six_by_step", [round(x, 3) for x in v["six_by_step"]], "total_exact", [round(x, 3) for x in v["total_exact_by_step"]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="d1")
    parser.add_argument("--families", default="routing,ledger")
    parser.add_argument("--exploratory", action="store_true")
    args = parser.parse_args()
    if args.exploratory:
        return exploratory(args)
    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    banned, _ = diagset.prior_groups_and_effective()
    receipt = {"steps": STEPS, "grid": {f: [n for n, _ in g] for f, g in GRID.items()}}
    with charged("mechanism", f"v3/repair-{args.tag}") as guard:
        assert mx.default_device() == mx.gpu
        receipt["device"] = str(mx.default_device())
        for family in args.families.split(","):
            t0 = time.monotonic()
            seed = f"d1-exec-{family}"
            pools = {T: gen(family, 2200, T, f"{seed}-train", lambda b: b < 70, frozenset(), 0.7) for T in (1, 2, 3)}
            seen = {c["lineage"] for v in pools.values() for c in v}
            dev = {"small": gen(family, 80, 3, f"{seed}-dev", lambda b: True, frozenset(), 1.0, seen),
                   "six": gen(family, 120, 6, f"{seed}-dev6", lambda b: 70 <= b < 82, banned, 0.12)}
            a4_test = gen(family, 300, 6, f"{seed}-test6", lambda b: b >= 82, banned, 0.18)
            banned_b = frozenset(banned) | {c["group"] for c in a4_test}
            fb = f"d1-exec-b-{family}"
            test6 = gen(family, 300 if family == "routing" else 240, 6, f"{fb}-test6", lambda b: b >= 82, banned_b, 0.18, pool=None if family == "routing" else 6000)
            stress = {T: gen(family, 100, T, f"{fb}-test{T}", lambda b: b >= 82, banned_b, 0.18) for T in (7, 8)}
            pool_h = gen(family, 1500 if family == "routing" else 240, 6, f"{fb}-handoff", lambda b: b >= 82, banned_b, 0.18, pool=None if family == "routing" else 6000)
            guard()
            trained, ablation = {}, {}
            for name, cfg in GRID[family]:
                model, last = fit(family, cfg, pools)
                trained[name] = model
                ablation[name] = {"cfg": cfg, "final_loss": last, **dev_scores(family, model, dev)}
                guard()
            best = max(GRID[family], key=lambda nc: (ablation[nc[0]]["six_final"], -len(nc[1])))[0]
            res = {"ablation_dev": ablation, "selected": best, "seconds": round(time.monotonic() - t0, 1), "test": {}}
            for name in sorted({best, "base"}):
                r, per_case, (normal, reset) = evaluate(family, trained[name], test6, stress, pool_h, dev["six"])
                res["test"][name] = r
                with (out / f"cases-{family}-{name}.jsonl").open("w") as fh:
                    for i, c in enumerate(test6):
                        fh.write(json.dumps(safe({"i": i, "group": c["group"],
                                                  "gold": {k: np.asarray(v[i]).tolist() for k, v in normal[1].items()},
                                                  "pred": [to_py({k: v[i:i + 1] for k, v in p.items()}) for p in normal[0]],
                                                  "reset": [to_py({k: v[i:i + 1] for k, v in p.items()}) for p in reset[0]]})) + "\n")
                with (out / f"handoff-{family}-{name}.json").open("w") as fh:
                    json.dump(safe(per_case), fh)
                guard()
            receipt[family] = res
            save(out / "summary.json", safe(receipt))
        receipt["peak_memory_gib"] = round(mx.get_peak_memory() / 2**30, 3)
    save(out / "summary.json", safe(receipt))
    for fam in args.families.split(","):
        r = receipt[fam]
        print(fam, "selected", r["selected"], {k: round(v["six_final"], 3) for k, v in r["ablation_dev"].items()})
        for k, v in r["test"].items():
            print("  ", k, "step1", round(v["step_one"], 3), "six", [round(x, 3) for x in v["complete_by_step"]], v["criteria"],
                  "handoff n", v["handoff"]["n"], "restore/reset own", round(v["handoff"]["cond"]["restore"]["own_full"], 3), round(v["handoff"]["cond"]["reset"]["own_full"], 3),
                  "swap donor", round(v["handoff"]["cond"]["swap"]["donor_full"], 3))


if __name__ == "__main__":
    main()
