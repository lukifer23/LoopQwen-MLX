"""A8 baseline: untouched Base in the exact no-exemplar, padded-prefix evaluation format of the fine-tuned arm."""

import json
import mlx.core as mx
from loopqwen.io import save
from loopqwen.v3 import features, native
from scripts import loopqwen_n1 as M
from scripts import loopqwen_n1_train as T
from scripts.loopqwen_n1_common import REPORT, charged

with charged("train", "n1/baseline-noE") as guard:
    assert mx.default_device() == mx.gpu
    frozen = features.Frozen()
    N = native.Native(frozen)
    res = {}
    snap0 = T.empty_snapshot(N)
    for ne in (3, 6, 12, 24):
        names, recs = M.handoff_eval(N, snap0, M.recall_pairs(ne, 40, 7), guard, seed0=500, prefix_fn=native.recall_prefix_pad)
        s = M.m3_summarize(names, recs)
        c = s["cond"]["all"]
        res[ne] = {k: {"own": c[k]["member_own_correct"], "donor": c[k]["donor_follow"]} for k in ("full", "kv_only", "gdn_only", "gdn_donor", "none")}
    out = REPORT / "train" / "baseline-noE"
    out.mkdir(parents=True, exist_ok=True)
    save(out / "summary.json", {"device": str(mx.default_device()), "base_ordinary_acc": T.ordinary(N), "results": res})
    print(json.dumps({n: (round(v["full"]["own"], 2), round(v["kv_only"]["own"], 2), round(v["gdn_only"]["own"], 2)) for n, v in res.items()}))
