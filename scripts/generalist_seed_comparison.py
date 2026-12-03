"""Estimate source-paired development effects conditional on two independently fitted seeds."""

import argparse
from collections import defaultdict

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, OUT, ROOT


def retained_lineages(cases, audit):
    keep = set(audit["retained_ids"])
    if keep | {v["id"] for v in audit["excluded"]} != {c["id"] for c in cases}:
        raise ValueError("Exposure audit differs from generation")
    # Give an individual company one vote even if multiple fiscal years occur.
    lineages = defaultdict(list)
    for i, g in enumerate(cases):
        if g["id"] in keep:
            source = (
                g["group"].split("/")[0]
                if g["family"] == "financial-reports"
                else g["group"]
            )
            lineages[(g["family"], source)].append(i)
    return keep, lineages


def compare(first, second, protocol, lineage_sensitivity=False):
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
    if lineage_sensitivity:
        exposure = OUT / "source-exposure.json"
        audit = read(exposure)["splits"][split]
        keep, lineages = retained_lineages(cases, audit)
        inputs[str(exposure)] = digest(exposure)
        scores = np.asarray(rows, dtype=np.int8)
        family_scores = defaultdict(list)
        for (family, _), ix in lineages.items():
            family_scores[family].append(scores[:, ix, :].mean(axis=1))
        rng = np.random.default_rng(12031)
        sensitivity = {}
        for k, endpoint in enumerate(("exact", "content")):
            draws = []
            means = []
            counts = {}
            for family, v in sorted(family_scores.items()):
                a, b, base = np.array(v)[:, :, k].T
                d = (a + b) / 2 - base
                draws.append(rng.choice(d, (10000, len(d))).mean(axis=1))
                means.append(d.mean())
                counts[family] = {
                    "lineages": len(v),
                    "first": float(a.mean()),
                    "second": float(b.mean()),
                    "base": float(base.mean()),
                }
            sensitivity[endpoint] = {
                "families": counts,
                "macro_gain": float(np.mean(means)),
                "conditional_95_interval": np.quantile(
                    np.mean(draws, axis=0), [0.025, 0.975]
                ).tolist(),
            }
        result = {
            "cohort": cohort,
            "arms": [first, second, "base"],
            "inputs": inputs,
            "requests": len(keep),
            "lineages": len(lineages),
            "results": sensitivity,
            "scope": "Open sensitivity. Exclude known source overlap, weight each surviving company or other source equally within family, then average over families. Intervals resample lineages conditional on the two fixed fits.",
        }
        save(
            OUT
            / "replication"
            / protocol
            / (first + "-and-" + second + "-source-disjoint-lineages.json"),
            result,
        )
        print(
            {
                k: (v["macro_gain"], v["conditional_95_interval"])
                for k, v in sensitivity.items()
            }
        )
        return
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


def delivery(first, second, protocol):
    panel = DATA / "development.json"
    if digest(panel) != read(ROOT / "panels.json")["splits"]["development"]["sha256"]:
        raise ValueError("Different source cohort")
    cases = read(panel)
    values = {}
    inputs = {}

    def state(r):
        if not r["delivered"]:
            return "no visible answer"
        return "visible at cap" if r["capped"] else "finished visible"

    for arm in ("base", first, second):
        path = OUT / "scores/development" / protocol / "batch-8" / (arm + ".json")
        audit = OUT / "content/development" / protocol / (arm + ".json")
        inputs[str(path)], inputs[str(audit)] = digest(path), digest(audit)
        rows = read(path)["rows"]
        screens = {r["id"]: r["screen"] for r in read(audit)["rows"]}
        if [(r["id"], r["group"]) for r in rows] != [
            (q["id"], q["group"]) for q in cases
        ]:
            raise ValueError("Unpaired deliveries")
        values[arm] = [
            (
                state(r),
                r["primary"],
                screens.get(r["id"], r.get("strict_checker", False)),
            )
            for r in rows
        ]
    data = {}
    for arm in (first, second):
        strata = {}
        for a, b in zip(values[arm], values["base"], strict=True):
            key = a[0] + " / " + b[0]
            c = strata.setdefault(
                key,
                {
                    "requests": 0,
                    "exact_rescues": 0,
                    "exact_spoils": 0,
                    "screen_rescues": 0,
                    "screen_spoils": 0,
                },
            )
            c["requests"] += 1
            for i, k in ((1, "exact"), (2, "screen")):
                c[k + "_rescues"] += bool(a[i] and not b[i])
                c[k + "_spoils"] += bool(b[i] and not a[i])
        data[arm] = strata
    save(
        OUT / "replication" / protocol / "preference-delivery.json",
        {
            "inputs": inputs,
            "cohort": digest(panel),
            "strata_candidate_then_base": data,
            "scope": "Description of observed outcomes. Joint completion depends on both readers. Its subset is not a causal sample of what would happen if both were forced to finish.",
        },
    )
    for arm, strata in data.items():
        print(arm, strata["finished visible / finished visible"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("first")
    cli.add_argument("second")
    cli.add_argument("--protocol", default="thinking")
    cli.add_argument("--lineage-sensitivity", action="store_true")
    cli.add_argument("--delivery", action="store_true")
    args = cli.parse_args()
    if args.delivery:
        delivery(args.first, args.second, args.protocol)
    else:
        compare(args.first, args.second, args.protocol, args.lineage_sensitivity)
