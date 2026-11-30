"""Development-distribution diagnosis of the m1 executor (never touches the frozen test panels)."""
import json
import sys
import numpy as np
import mlx.core as mx
from loopqwen.io import save
from loopqwen.v3 import memory as M, memory_model as MM, clean
from scripts import loopqwen_v3_memory as S
from scripts.loopqwen_v3_common import charged

tag = sys.argv[1] if len(sys.argv) > 1 else "a"
panel = S.load_panel()
S.CK[0] = S.DATA / "ckpt" / tag
S.PANEL_DIGEST[0] = panel["digest"]
excl = set(panel["train_spec"]["excluded_groups"])
cases = {}
for T in (1, 2, 3):
    cs = []
    for c in M.stream_cases(f"m1-diag:{T}", T):
        if M.group_of(c) in excl:
            continue
        cs.append(c)
        if len(cs) >= 1500:
            break
    cases[T] = cs
with charged("mechanism", f"v3/memory-diag-{tag}") as guard:
    model, gen = S.restore_model()
    out = {"checkpoint": gen.name, "heldout_lineage_cases": 1500}
    for T, cs in cases.items():
        a = MM.encode(cs)
        h = model.start(mx.array(a["stock0"]), mx.array(a["price0"]))
        _, trail = MM.rollout(model, h, a, 0, T)
        rows = []
        for t, ht in enumerate(trail):
            d = MM.decode(model, ht)
            s_ok = (d["stock"] == a["stock"][:, t]).all(-1); p_ok = (d["price"] == a["price"][:, t]).all(-1)
            t_ok = d["total"] == a["total"][:, t]; sub_ok = d["sub"] == a["sub"][:, t]
            pol_ok = (d["poltype"] == a["poltype"][:, t]).all(-1)
            has_pol = (a["poltype"][:, t] > 0).any(-1)
            kinds = a["kind"][:, t]
            per_kind = {clean.KINDS[k]: {"n": int((kinds == k).sum()), "total_exact": float(t_ok[kinds == k].mean()) if (kinds == k).any() else None,
                                         "sub_exact": float(sub_ok[kinds == k].mean()) if (kinds == k).any() else None,
                                         "stock_price": float((s_ok & p_ok)[kinds == k].mean()) if (kinds == k).any() else None}
                        for k in range(7)}
            rows.append({"step": t + 1, "stock": float(s_ok.mean()), "price": float(p_ok.mean()), "subtotal": float(sub_ok.mean()),
                         "total_exact": float(t_ok.mean()), "total_mae": float(np.abs(d["total"] - a["total"][:, t]).mean()),
                         "policy_types_exact": float(pol_ok.mean()), "total_exact_when_policy": float(t_ok[has_pol].mean()) if has_pol.any() else None,
                         "total_exact_when_no_policy": float(t_ok[~has_pol].mean()) if (~has_pol).any() else None,
                         "by_op_kind": per_kind})
        out[f"depth{T}"] = rows
    guard()
    save(M.__dict__.get('OUT', S.OUT) / f"diag-{tag}.json", S.safe(out))
    for T in (1, 2, 3):
        for r in out[f"depth{T}"]:
            print(f"T{T} step{r['step']} stock {r['stock']:.2f} price {r['price']:.2f} sub {r['subtotal']:.2f} total {r['total_exact']:.2f} mae {r['total_mae']:.2f} pol {r['policy_types_exact']:.2f} | pol-present total {r['total_exact_when_policy']} no-pol {r['total_exact_when_no_policy']}")
    r = out["depth1"][0]["by_op_kind"]
    print({k: (v['n'], v['total_exact'], v['sub_exact']) for k, v in r.items()})
