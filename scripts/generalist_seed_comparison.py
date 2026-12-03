"""Estimate source-paired development effects conditional on two independently fitted seeds."""

import argparse
from collections import defaultdict

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, OUT, ROOT


def compare(first, second, protocol):
    if "-12031-" not in first or first.replace("-12031-", "-28019-", 1) != second:
        raise ValueError(
            "Expected one model recipe and precision at both independent seeds"
        )
    split = "development"
    panel = DATA / (split + ".json")
    cohort = digest(panel)
    if cohort != read(ROOT / "panels.json")["splits"][split]["sha256"]:
        raise ValueError("Changed development cohort")
    cases = read(panel)
    ids = [g["id"] for g in cases]
    groups = [g["group"] for g in cases]
    if len(set(groups)) != len(cases) or len(set(ids)) != len(cases):
        raise ValueError("This estimator requires one request per independent source")
    inputs = {}
    rows = []
    seconds = {}
    for arm in (first, second, "base"):
        score = OUT / "scores" / split / protocol / "batch-8" / (arm + ".json")
        content = OUT / "content" / split / protocol / (arm + ".json")
        inputs[str(score)] = digest(score)
        inputs[str(content)] = digest(content)
        s = read(score)
        screen = {r["id"]: r["screen"] for r in read(content)["rows"]}
        if [(r["id"], r["group"]) for r in s["rows"]] != list(
            zip(ids, groups, strict=True)
        ):
            raise ValueError(f"Unpaired sources for {arm}")
        seconds[arm] = s["seconds"]
        rows.append(
            [
                (
                    r["primary"],
                    screen[r["id"]] if r["id"] in screen else r["strict_checker"],
                )
                for r in s["rows"]
            ]
        )
    scores = np.asarray(rows, dtype=np.int8)
    families = defaultdict(list)
    for i, g in enumerate(cases):
        families[g["family"]].append(i)
    results = {}
    for k, endpoint in enumerate(("exact", "content")):
        rng = np.random.default_rng(12031)
        strata = {}
        draws = []
        gains = []
        for family, idx in sorted(families.items()):
            a, b, base = scores[:, idx, k]
            differences = (a + b) * 0.5 - base
            boot = rng.choice(differences, size=(10000, len(idx))).mean(axis=1)
            draws.append(boot)
            gains.append(float(differences.mean()))
            strata[family] = {
                "sources": len(idx),
                "first": int(a.sum()),
                "second": int(b.sum()),
                "base": int(base.sum()),
                "both_students_correct": int((a & b).sum()),
                "first_only": int((a & (1 - b)).sum()),
                "second_only": int((b & (1 - a)).sum()),
                "both_students_wrong": int(((1 - a) & (1 - b)).sum()),
                "both_rescue_base": int((a & b & (1 - base)).sum()),
                "both_spoil_base": int(((1 - a) & (1 - b) & base).sum()),
                "mean_gain": gains[-1],
                "interval": np.quantile(boot, [0.025, 0.975]).tolist(),
            }
        results[endpoint] = {
            "families": strata,
            "macro_gain": float(np.mean(gains)),
            "conditional_95_interval": np.quantile(
                np.mean(draws, axis=0), [0.025, 0.975]
            ).tolist(),
        }
    result = {
        "arms": [first, second, "base"],
        "cohort": cohort,
        "inputs": inputs,
        "service_seconds": seconds,
        "results": results,
        "scope": "One score per independent source, averaged over the two fixed fits before resampling sources within family. The interval describes source sampling conditional on these fitted seeds. Both arms are independent deployments; no answer selection or ensemble is used.",
    }
    save(OUT / "replication" / protocol / (first + "-and-" + second + ".json"), result)
    print(
        {k: (v["macro_gain"], v["conditional_95_interval"]) for k, v in results.items()}
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("first")
    cli.add_argument("second")
    cli.add_argument("--protocol", default="thinking")
    compare(**vars(cli.parse_args()))
