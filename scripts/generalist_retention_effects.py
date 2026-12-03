"""Compare ordinary-language losses on paired books or documentation chapters."""

import argparse
from collections import defaultdict

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_material import OUT


def effects(arm, control):
    folder = OUT / "retention"
    files = [folder / (a + ".json") for a in (control, arm)]
    a, b = [{r["id"]: r for r in read(p)["rows"]} for p in files]
    if a.keys() != b.keys():
        raise ValueError("Retention cohorts differ")
    result = {}
    for f in ["books", "documentation"]:
        groups = defaultdict(list)
        for k, x in a.items():
            if x["family"] != f:
                continue
            y = b[k]
            if x["group"] != y["group"] or x["tokens"] != y["tokens"]:
                raise ValueError(k)
            groups[x["group"]].append((x["ll"][0] - y["ll"][0], sum(x["tokens"])))
        values = np.array(
            [
                [sum(x[0] for x in rs), sum(x[1] for x in rs)]
                for _, rs in sorted(groups.items())
            ]
        )
        rng = np.random.default_rng(27865)
        draws = values[rng.integers(0, len(values), (20000, len(values)))].sum(1)
        result[f] = {
            "sources": len(groups),
            "nll_penalty": float(values[:, 0].sum() / values[:, 1].sum()),
            "interval": np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975]).tolist(),
        }
    save(
        OUT / "retention-effects" / (arm + "-vs-" + control + ".json"),
        {
            "candidate": arm,
            "comparison": control,
            "inputs": list(map(digest, files)),
            "bootstraps": 20000,
            "measurements": result,
        },
    )
    print(arm, control, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("control")
    effects(**vars(p.parse_args()))
