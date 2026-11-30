"""Dev-pair error anatomy (frozen dev pairs only; never the test panels)."""
import sys
import numpy as np
import mlx.core as mx
from loopqwen.io import save
from loopqwen.v3 import memory_model as MM
from scripts import loopqwen_v3_memory as S
from scripts.loopqwen_v3_common import charged

tag = sys.argv[1]
panel = S.load_panel()
S.CK[0] = S.DATA / "ckpt" / tag
S.PANEL_DIGEST[0] = panel["digest"]
rows = [r for r in panel["dev_pairs"] if r["panel"] == "dev_hp3"]
with charged("mechanism", f"v3/memory-devdiag-{tag}") as guard:
    model, gen = S.restore_model()
    res = {}
    for j in sorted({r["j"] for r in rows}):
        rs = [r for r in rows if r["j"] == j]
        recs = []
        for side in ("a", "b"):
            a = MM.encode([S.case_of(r, side) for r in rs])
            T = a["kind"].shape[1]
            h = model.start(mx.array(a["stock0"]), mx.array(a["price0"]))
            hj, _ = MM.rollout(model, h, a, 0, j)
            d = MM.decode(model, hj)
            hf, _ = MM.rollout(model, hj, a, j, T)
            df = MM.decode(model, hf)
            pol = a["poltype"][:, j - 1]; present = pol > 0
            recs.append({
                "boundary_types_exact": float((d["poltype"] == pol).all(-1).mean()),
                "boundary_pct_abs_err_mean": float(np.abs(d["polpct"] - a["polpct"][:, j - 1])[present].mean()),
                "boundary_pct_within_1": float((np.abs(d["polpct"] - a["polpct"][:, j - 1]) < 1.0)[present].mean()),
                "boundary_total_exact": float((d["total"] == a["total"][:, j - 1]).mean()),
                "boundary_stock_price_exact": float(((d["stock"] == a["stock"][:, j - 1]).all(-1) & (d["price"] == a["price"][:, j - 1]).all(-1)).mean()),
                "final_stock_price_exact": float(((df["stock"] == a["stock"][:, -1]).all(-1) & (df["price"] == a["price"][:, -1]).all(-1)).mean()),
                "final_sub_exact": float((df["sub"] == a["sub"][:, -1]).mean()),
                "final_total_exact": float((df["total"] == a["total"][:, -1]).mean()),
                "final_total_abs_err": {str(k): float(v) for k, v in zip(*np.unique(np.minimum(np.abs(df["total"] - a["total"][:, -1]), 3), return_counts=True))},
                "final_total_err_given_sub_right": float(((df["total"] != a["total"][:, -1]) & (df["sub"] == a["sub"][:, -1])).sum() / max((df["sub"] == a["sub"][:, -1]).sum(), 1))})
        res[f"j{j}"] = {"n": len(rs), "a": recs[0], "b": recs[1]}
    guard()
    save(S.OUT / f"devdiag-{tag}.json", S.safe(res))
    import json
    print(json.dumps(S.safe(res), indent=0)[:2600])
