"""Exploratory (development cases only): step-one exactness by operation kind for the ledger transition."""
import json
import numpy as np
import mlx.core as mx
from loopqwen.io import save
from loopqwen.v3 import diagset
from scripts.loopqwen_v3_common import REPORT, charged
from scripts.loopqwen_v3_exec import gen, per_step
from scripts.loopqwen_v3_repair import fit

with charged("mechanism", "v3/repair-opbreakdown") as guard:
    banned, _ = diagset.prior_groups_and_effective()
    seed = "d1-exec-ledger"
    pools = {T: gen("ledger", 2200, T, f"{seed}-train", lambda b: b < 70, frozenset(), 0.7) for T in (1, 2, 3)}
    dev = gen("ledger", 300, 1, f"{seed}-opdev", lambda b: True, frozenset(), 1.0, {c["lineage"] for v in pools.values() for c in v})
    model, _ = fit("ledger", {}, pools)
    s = per_step("ledger", model, dev)
    ok = s[2][0][1]
    kinds = [c["instance"]["moves"][0]["kind"] for c in dev]
    out = {}
    for k in sorted(set(kinds)):
        sel = np.array([x == k for x in kinds])
        out[k] = {"n": int(sel.sum()), "stock": float(ok["stock"][sel].mean()), "price": float(ok["price"][sel].mean()),
                  "total_exact": float(ok["total_exact"][sel].mean())}
    save(REPORT / "diag" / "repair" / "d1-ledger" / "opbreakdown.json", out)
    print(json.dumps(out, indent=1))
