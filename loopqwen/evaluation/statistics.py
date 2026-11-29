"""Paired seed and stratified-item resampling uncertainty for the registered final study."""

import math
import statistics
from collections import defaultdict
from pathlib import Path

from ..io import evaluation_record, read, save


def exact_mcnemar(a, b):
    n = a + b
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2**n)


def discordant_interval(wins, losses):
    """Invert equal-tailed binomial tests for the loop win share among discordant pairs."""
    n = wins + losses
    if n == 0:
        return None

    def upper(k):
        if k == n:
            return 1.0
        lo, hi = 0.0, 1.0
        for _ in range(60):
            p = (lo + hi) / 2
            cdf = sum(math.comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(k + 1))
            if cdf > 0.025:
                lo = p
            else:
                hi = p
        return (lo + hi) / 2

    return 1 - upper(losses), upper(wins)


def paired(left, right):
    import numpy as np

    if [r["id"] for r in left] != [r["id"] for r in right]:
        raise ValueError("IDs differ")
    diff = np.array(
        [int(r["correct"]) - int(l["correct"]) for l, r in zip(left, right)]
    )
    wins = int((diff > 0).sum())
    losses = int((diff < 0).sum())
    return diff, {
        "dense": sum(r["correct"] for r in left),
        "loop": sum(r["correct"] for r in right),
        "wins": wins,
        "losses": losses,
        "n": len(left),
        "difference": float(diff.mean()),
        "mcnemar": exact_mcnemar(wins, losses),
    }


def summarize(name="phase2_confirm"):
    import numpy as np

    m = read(Path("experiments") / (name + ".json"))
    root = Path("outputs/phase2") / name
    result = {}
    for split in m["splits"]:
        for protocol in ("answer", "trace"):
            for control in ("dense", "time"):
                items = []
                ids = []
                per_seed = []
                groups = defaultdict(list)
                strata = defaultdict(list)
                for left, right in m["matched"]:
                    if control == "time":
                        left = left.removesuffix("_dense") + "_time"
                    a, b = [read(evaluation_record(root, run)) for run in (left, right)]
                    aa, bb = [
                        entry["scores"][split][protocol]["generations"]["records"]
                        for entry in (a, b)
                    ]
                    diff, s = paired(aa, bb)
                    if items and ids != [r["id"] for r in aa]:
                        raise ValueError("Seed pair uses different items")
                    if not items:
                        ids = [r["id"] for r in aa]
                        for i, r in enumerate(aa):
                            strata[r["category"]].append(i)
                    for i, r in enumerate(aa):
                        for key in ("category", "complexity", "steps"):
                            groups[f"{key}={r[key]}"].append(
                                [int(r["correct"]), int(bb[i]["correct"])]
                            )
                    items.append(diff)
                    per_seed.append(s | {"seed": a["training"]["seed"]})
                arr = np.stack(items)
                rng = np.random.default_rng(773)
                dist = []
                for _ in range(4000):
                    seed_idx = rng.integers(len(items), size=len(items))
                    indices = np.concatenate(
                        [
                            rng.choice(idx, len(idx), replace=True)
                            for idx in strata.values()
                        ]
                    )
                    dist.append(arr[seed_idx][:, indices].mean())
                summary = {}
                for arm in ("dense", "loop"):
                    acc = [s[arm] / s["n"] for s in per_seed]
                    summary[arm] = {
                        "mean": statistics.mean(acc),
                        "sd": statistics.stdev(acc),
                    }
                result[f"{split}/{protocol}/{control}"] = {
                    "seeds": per_seed,
                    "accuracy": summary,
                    "mean_difference": float(arr.mean()),
                    "paired_ci95": np.percentile(dist, [2.5, 97.5]).tolist(),
                    "groups": {
                        k: {
                            "items_per_seed": len(v) // len(items),
                            "dense_accuracy": float(np.mean(v, axis=0)[0]),
                            "loop_accuracy": float(np.mean(v, axis=0)[1]),
                        }
                        for k, v in groups.items()
                    },
                }
    save(root / "paired.json", result)
    return result


if __name__ == "__main__":
    summarize()
