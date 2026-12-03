"""Prospective short-answer confidence routing using a threshold fitted on mining worlds."""

from collections import Counter, defaultdict
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from loopqwen.io import read, save
from loopqwen.v3 import features
from scripts.procedure_attempts import ROOT, OUT, BUDGET
from scripts.procedure_revision import records
from scripts.loopqwen_n1 import exemplars
from scripts.routing_successor import install
from scripts.middle_depth_budget import worker


def measure(f, guard):
    from pathlib import Path
    from scripts.routing_successor import logits, new_cache
    from loopqwen.io import digest

    text, tok = f.text, f.tokenizer
    install(text)
    delta = Path("adapters/routing-successor/k1.safetensors")
    if digest(delta) != read(delta.parent / "release.json")["k1"]["sha"]:
        raise ValueError(delta)
    text.load_weights(str(delta), strict=False)
    text.eval()
    cohorts = {}
    for split in ("mining", "routing-dev"):
        joined = {r["id"]: r for r in records(split)}
        cases = []
        for w in read(ROOT / (split + ".json")):
            row = joined[w["id"]]
            p = read(OUT / split / "k1" / (w["id"] + ".json"))["results"]["answer"]
            ids = tok.encode(exemplars("answer") + w["prompt"])
            cache = new_cache(text, 1)
            for i in range(0, len(ids), 128):
                lg = logits(text, ids[i : i + 128], 1, cache)[0, -1]
                mx.eval(lg)
            margins = []
            logps = []
            for i, t in enumerate(p["ids"]):
                if int(mx.argmax(lg)) != t:
                    raise ValueError("cached replay changed prediction " + w["id"])
                if tok.decode([t]).strip() in w["instance"]["nodes"]:
                    # A measurable decision confidence at the station token, before seeing a trace.
                    values = mx.sort(lg)
                    margins.append(float(values[-1] - values[-2]))
                    logps.append(float(nn.log_softmax(lg)[t]))
                if i + 1 < len(p["ids"]):
                    lg = logits(text, [t], 1, cache)[0, -1]
            cases.append(
                dict(
                    id=row["id"],
                    group=row["group"],
                    depth=row["depth"],
                    length=len(ids),
                    margin=min(margins, default=0),
                    logprob=min(logps, default=-30),
                    short=row["picks"]["answer"] == row["gold"],
                    trace=row["picks"]["trace"] == row["gold"],
                    short_seconds=row["seconds"]["answer"],
                    trace_seconds=row["seconds"]["trace"],
                )
            )
            guard()
        cohorts[split] = cases
    result = {}
    for field, direction in (("margin", -1), ("length", 1), ("depth", 1)):
        source = cohorts["mining"]
        levels = sorted({direction * r[field] for r in source})

        def outcome(rs, cut):
            summary = Counter()
            differential = defaultdict(list)
            for r in rs:
                use = direction * r[field] >= cut
                correct = r["trace"] if use else r["short"]
                summary["n"] += 1
                summary["correct"] += correct
                summary["escalated"] += use
                summary["rescued"] += correct and not r["short"]
                summary["spoiled"] += r["short"] and not correct
                summary["unnecessary"] += use and (r["short"] or not r["trace"])
                summary["both_wrong"] += not correct and not r["short"]
                summary["seconds"] += r["short_seconds"] + (
                    r["trace_seconds"] if use else 0
                )
                differential[r["group"]].append(int(correct) - int(r["short"]))
            rng = np.random.default_rng(2811)
            groups = list(differential.values())
            draws = rng.integers(len(groups), size=(4096, len(groups)))
            sums = np.array(list(map(sum, groups)))
            sizes = np.array(list(map(len, groups)))
            interval = np.quantile(
                sums[draws].sum(axis=1) / sizes[draws].sum(axis=1), [0.025, 0.975]
            ).tolist()
            return dict(**summary, interval=interval)

        # Include no escalation. Ties favor smaller serial decode cost.
        choices = [(cut, outcome(source, cut)) for cut in levels + [max(levels) + 1]]
        cut, train = max(choices, key=lambda z: (z[1]["correct"], -z[1]["seconds"]))
        result[field] = dict(
            cut=cut,
            direction=direction,
            mining=train,
            development=outcome(cohorts["routing-dev"], cut),
        )
    save(OUT / "confidence.json", dict(cohorts=cohorts, rules=result))


if __name__ == "__main__":
    with worker("procedure", "short-confidence", root=OUT, budgets=BUDGET) as guard:
        measure(features.Frozen(), guard)
