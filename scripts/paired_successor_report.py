"""A12 world-paired inference, retention and charged machine costs from raw shards."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
from loopqwen.io import read, save
from scripts.paired_successor_data import OUT
from scripts.paired_successor import panel


def ci(x):
    a = np.array(x, dtype=float)
    rng = np.random.default_rng(41039)
    draws = [a[rng.integers(0, len(a), (250, len(a)))].mean(axis=1) for _ in range(40)]
    lo, hi = np.quantile(np.concatenate(draws), [0.025, 0.975])
    return dict(points=100 * float(a.mean()), lo=100 * float(lo), hi=100 * float(hi))


def collect(folder):
    return [r for f in sorted(folder.glob("*.json")) for r in read(f)["rows"]]


def main():
    arms = ("base", "mixed", "twin")
    raw = {a: collect(OUT / "recall" / a) for a in arms}
    expected = [
        (r["id"], m, c)
        for r in panel("confirmation")
        for m in (0, 1)
        for c in ("full", "gdn")
    ]
    for a, rs in raw.items():
        assert [(r["world"], r["member"], r["regime"]) for r in rs] == expected
    results = {}
    examples = {}
    contrasts = {}
    for n in (6, 12, 24):
        for mode in ("full", "gdn"):
            sub = {
                a: [r for r in rs if r["n"] == n and r["regime"] == mode]
                for a, rs in raw.items()
            }
            for a, rs in sub.items():
                pred = np.array([r["correct"] for r in rs]).reshape(-1, 2)
                times = [sum(r["times"].values()) for r in rs]
                results[f"{a}/{n}/{mode}"] = dict(
                    correct=int(pred.sum()),
                    n=pred.size,
                    complete=int(pred.all(axis=1).sum()),
                    pairs=len(pred),
                    wall_s=sum(times),
                    median_s=float(np.median(times)),
                    p95_s=float(np.quantile(times, 0.95)),
                    interval=ci(pred.mean(axis=1)),
                )
            for a, b in (("mixed", "twin"), ("mixed", "base"), ("twin", "base")):
                diff = np.array(
                    [
                        int(x["correct"]) - int(y["correct"])
                        for x, y in zip(sub[a], sub[b])
                    ]
                ).reshape(-1, 2)
                contrasts[f"{a}-{b}/{n}/{mode}"] = ci(diff.mean(axis=1))
            if mode == "gdn" and n == 6:
                target = "positive"
            elif mode == "full":
                target = "regression"
            else:
                continue
            for x, y, z in zip(sub["mixed"], sub["twin"], sub["base"]):
                if (target == "positive" and x["correct"] and not y["correct"]) or (
                    target == "regression"
                    and not x["correct"]
                    and (y["correct"] or z["correct"])
                ):
                    examples.setdefault(target, dict(mixed=x, twin=y, base=z))
                    break
    primary = contrasts["mixed-twin/6/gdn"]
    verdict = (
        primary["points"] >= 10
        and primary["lo"] > 0
        and results["mixed/6/gdn"]["interval"]["points"] >= 80
    )
    result = dict(
        primary_pass=bool(verdict), summary=results, deltas=contrasts, examples=examples
    )
    retention = {a: collect(OUT / "retention" / a) for a in arms}
    if all(len(rs) == 1408 for rs in retention.values()):
        result["retention"] = {}
        assert all(
            [r["id"] for r in rs] == [r["id"] for r in retention["base"]]
            for rs in retention.values()
        )
        for mode in ("likelihood", "free"):
            sub = {
                a: np.array([r["correct"] for r in rs if r["split"] == mode], int)
                for a, rs in retention.items()
            }
            s = {"counts": {a: [int(v.sum()), len(v)] for a, v in sub.items()}}
            for a, b in (("mixed", "base"), ("twin", "base"), ("mixed", "twin")):
                delta = ci(sub[a] - sub[b])
                s[a + "-" + b] = dict(**delta, clears_margin=delta["lo"] > -3)
            result["retention"][mode] = s
    save(OUT / "result.json", result)


if __name__ == "__main__":
    main()
