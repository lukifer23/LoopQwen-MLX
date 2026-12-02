"""Price the full historical fourteen-condition diagnostic with and without exact aliases."""

from collections import defaultdict
from statistics import median

from loopqwen.io import save
from loopqwen.v3 import features, native
from scripts import loopqwen_n1 as n1
from scripts.loopqwen_n1_train import empty_snapshot
from scripts.middle_depth_budget import worker
from scripts.native_handoff import (
    OUT,
    load_weights,
    prediction,
    rows,
    timed,
    write_prefix,
)


def run(net, row, empty, reuse, guard):
    times = defaultdict(float)
    preds = {}
    calls = 0
    with timed(times, "evaluation"):
        snaps = [write_prefix(net, ids, times) for ids in row["prefix_ids"]]
        suffix = row["suffix_ids"][0]
        for member in (0, 1):
            own, don = snaps[member], snaps[1 - member]
            only = net.mix(own, empty)
            with timed(times, "noise"):
                noise = net.mix(net.noised(own, don, 500), empty)
            specs = {
                "full": own,
                "donor_full": don,
                "gdn_only": only,
                "gdn_donor": net.mix(don, empty),
                "kv_only": net.mix(empty, own),
                "kv_donor": net.mix(empty, don),
                "none": empty,
                "noise_gdn": noise,
            }
            for i in range(6):
                specs[f"group{i}"] = n1.patch_layers(
                    only, don, set(net.gdn[i * 3 : i * 3 + 3])
                )
            for label, snap in specs.items():
                if reuse and (
                    label in ("donor_full", "gdn_donor", "kv_donor")
                    or member
                    and label == "none"
                ):
                    continue
                preds[f"{member}/{label}"] = prediction(net, snap, suffix, times)
                calls += 1
                guard()
        if reuse:
            preds["1/none"] = preds["0/none"]
            for m in (0, 1):
                for alias, src in [
                    ("donor_full", "full"),
                    ("gdn_donor", "gdn_only"),
                    ("kv_donor", "kv_only"),
                ]:
                    preds[f"{m}/{alias}"] = preds[f"{1 - m}/{src}"]
        with timed(times, "historical_scoring"):
            scores = {k: n1.recall_parse(v["text"]) for k, v in preds.items()}
    return {
        "generations": calls,
        "seconds": dict(times),
        "scores": scores,
        "predictions": preds,
    }


def main():
    results = []
    with worker(
        "diagnostic", "historical-aliases", root=OUT, budgets={"diagnostic": 2700}
    ) as guard:
        net = native.Native(features.Frozen())
        weights = load_weights(net.text)
        net.text.load_weights(list(weights["tuned"].items()), strict=False)
        empty = empty_snapshot(net)
        row = next(rows())
        for rep in range(3):
            for reuse in (False, True) if rep % 2 == 0 else (True, False):
                result = run(net, row, empty, reuse, guard)
                if results and results[0]["predictions"] != result["predictions"]:
                    raise ValueError("diagnostic alias mismatch")
                results.append(dict(reuse=reuse, rep=rep, **result))
        save(
            OUT / "historical-diagnostic-cost.json",
            {
                "id": row["id"],
                "runs": results,
                "warm_seconds": {
                    str(flag): median(
                        x["seconds"]["evaluation"]
                        for x in results
                        if x["rep"] and x["reuse"] == flag
                    )
                    for flag in (False, True)
                },
            },
        )


if __name__ == "__main__":
    main()
