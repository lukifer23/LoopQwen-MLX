"""Recompute complete-world outcomes, paired revisions and disaggregated capability scores."""

from collections import defaultdict
import math
import numpy as np
from loopqwen.io import read, save
from scripts.procedure_layout import OUT


def summarize(groups):
    rows = [x for world in groups.values() for x in world]
    valid = [x for x in rows if "pick" in x]
    structured = [x for x in rows if "malformed" in x]
    delivered = [x for x in rows if "delivered" in x]
    query_seconds = sum(x.get("seconds", 0) for x in rows)
    startup = sum(
        x.get("write_seconds", 0)
        for x in rows
        if x.get("query", x.get("question")) == 0
    )
    total = query_seconds + startup
    return dict(
        worlds=len(groups),
        complete=sum(all(x["correct"] for x in g) for g in groups.values()),
        correct=sum(x["correct"] for x in rows),
        answers=len(rows),
        malformed=sum(x["pick"] is None for x in valid)
        if valid
        else (sum(x["malformed"] for x in structured) if structured else None),
        abstained=sum(x["pick"] == "unknown" for x in valid)
        if valid
        else (
            sum(x["delivered"].strip().lower() == "unknown" for x in delivered)
            if delivered
            else None
        ),
        capped=sum(x.get("stop") == "length" for x in rows),
        query_seconds=query_seconds,
        write_seconds=startup,
        seconds=total,
        correct_jobs_per_minute=60
        * sum(all(x["correct"] for x in g) for g in groups.values())
        / total
        if total
        else None,
    )


def paired(first, second):
    if first.keys() != second.keys():
        raise ValueError("worlds differ")
    a = np.array([all(x["correct"] for x in first[w]) for w in sorted(first)], int)
    b = np.array([all(x["correct"] for x in second[w]) for w in sorted(first)], int)
    diff = a - b
    sample = np.random.default_rng(61824).choice(diff, (20000, len(diff)))
    return dict(
        worlds=len(a),
        rescued=int(sum(diff > 0)),
        spoiled=int(sum(diff < 0)),
        both_wrong=int(sum((a + b) == 0)),
        both_correct=int(sum((a + b) == 2)),
        gain=float(diff.mean()),
        paired_percentile_interval=np.quantile(sample.mean(1), [0.025, 0.975]).tolist(),
        exact_two_sided_discordance_upper_if_zero=float(1 - 0.025 ** (1 / len(diff)))
        if not diff.any()
        else None,
        individual_summary=summarize(first),
    )


def collect():
    report = {}
    pooled = [{}, {}]
    seed_results = {}
    for directory, arms in (
        ("predictions", ("recurrent-192", "twin-192")),
        ("replication", ("recurrent-seed63119-192", "twin-seed63119-192")),
    ):
        groups = []
        for j, arm in enumerate(arms):
            w = 2 if j == 0 else 1
            g = {}
            for path in sorted((OUT / directory / arm).glob("*.json")):
                row = read(path)
                if row["family"] == "single":
                    g[row["id"]] = [
                        x for x in row["results"] if x["w"] == w and x["r"] == 1
                    ]
                    if len(g[row["id"]]) != 4:
                        raise ValueError(row["id"])
            groups.append(g)
            pooled[j].update(g)
        seed_results[directory] = dict(
            paired=paired(*groups), twin=summarize(groups[1])
        )
    report["material_edits"] = dict(by_fit=seed_results, combined=paired(*pooled))
    for source in (
        "rules-eval",
        "rules-eval-71093",
        "four-state",
        "shared-confirmation",
    ):
        books = {
            p.stem: {r["id"]: r for r in read(p)}
            for p in sorted((OUT / source).glob("*.json"))
        }
        if not {"base", "r1", "k1", "w2"}.issubset(books):
            continue
        primary = {}
        for label, depth in (
            ("all", {1, 2, 3}),
            ("trained_depth", {1, 2}),
            ("unseen_depth", {3}),
            ("one_operation", {1}),
            ("two_operations", {2}),
        ):
            groups = {
                arm: {k: v["results"] for k, v in rows.items() if v["depth"] in depth}
                for arm, rows in books.items()
            }
            primary[label] = dict(
                arms={a: summarize(g) for a, g in groups.items()},
                vs_twin=paired(groups["w2"], groups["k1"]),
                k1_vs_initial=paired(groups["k1"], groups["r1"]),
                loop_vs_initial=paired(groups["w2"], groups["r1"]),
                loop_vs_base=paired(groups["w2"], groups["base"]),
            )
            if {"k1-seed71093", "w2-seed71093"}.issubset(groups):
                primary[label]["replication_k1_vs_initial"] = paired(
                    groups["k1-seed71093"], groups["r1"]
                )
                primary[label]["replication_loop_vs_initial"] = paired(
                    groups["w2-seed71093"], groups["r1"]
                )
                primary[label]["replication_vs_twin"] = paired(
                    groups["w2-seed71093"], groups["k1-seed71093"]
                )
        report[source] = primary
    dev = read(OUT / "rules-dev" / "k1-400.json")
    other = read(OUT / "rules-dev" / "w2-400.json")
    pilot = np.array(
        [
            int(a["complete"]) - int(b["complete"])
            for a, b in zip(dev, other, strict=True)
        ]
    )
    report["planning"] = dict(
        pilot_worlds=len(dev),
        sample_sd=float(pilot.std(ddof=1)),
        approximate_n_for_5pp_at_80pct_power=math.ceil(
            (2.80 / 0.05) ** 2
            * (pilot.var(ddof=1) if pilot.any() else 1 - 0.025 ** (1 / len(pilot)))
        ),
        degenerate_pilot=not bool(pilot.any()),
        note="Normal approximation for independent worlds. If no discordances at 400 updates, bound variance using the exact 95% upper discordance bound. The initial 64 worlds per fit are below this quantity. The subsequent cohort enrolls 360.",
    )
    for domain in (
        "git-holdout",
        "nested-sql",
        "rule-competitors",
        "reading",
        "longmem",
        "policy-jobs",
        "tool-boundaries",
        "prompt-calibration",
    ):
        table = {}
        for p in sorted((OUT / domain).glob("*.json")):
            obj = read(p)
            if domain == "prompt-calibration":
                table[p.stem] = dict(
                    selected=obj["selected"],
                    sensitivity={
                        k: {term: v[term] for term in ("correct", "seconds")}
                        for k, v in obj["sensitivity"].items()
                    },
                )
                continue
            grouped = defaultdict(lambda: defaultdict(list))
            for x in obj["rows"]:
                mode = x.get("mode", "all")
                world = x.get("world", x.get("id", x.get("source")))
                if world is None:
                    raise ValueError((domain, list(x)))
                if domain == "tool-boundaries":
                    x = dict(
                        x,
                        seconds=x["prediction"]["seconds"]
                        + (x["call"] or {}).get("seconds", 0),
                        stop=x["prediction"]["stop"],
                        delivered=x["prediction"]["delivered"],
                    )
                if domain == "policy-jobs":
                    x = dict(x, correct=x["complete"])
                grouped[mode][world].append(x)
            table[p.stem] = {mode: summarize(v) for mode, v in grouped.items()}
            if domain == "tool-boundaries":
                for mode, groups in grouped.items():
                    rows = [r for g in groups.values() for r in g]
                    table[p.stem][mode]["components"] = dict(
                        source_rows_located=sum(all(r["located"]) for r in rows)
                        if mode == "retrieval"
                        else len(rows),
                        operation=sum(r["operation_present"] for r in rows),
                        operands=sum(r["operands_present"] for r in rows),
                        returned=sum(r["execution_error"] is None for r in rows),
                        execution_correct=sum(r["execution_correct"] for r in rows),
                        followed_return=sum(r["followed_supplied"] for r in rows),
                    )
            if domain == "policy-jobs":
                table[p.stem]["all"]["components"] = {
                    field: sum(r[field] for r in obj["rows"])
                    for field in (
                        "cap",
                        "action",
                        "clauses",
                        "rationale",
                        "complete",
                        "malformed",
                    )
                }
        report[domain] = table
    oracle = OUT / "oracle-bank.json"
    if oracle.exists():
        records = read(oracle)["rows"]
        report["oracle-bank"] = {}
        for condition in ("original", "optimized", "paraphrase"):
            groups = defaultdict(list)
            for r in records:
                for output, gold in zip(r[condition], r["gold"], strict=True):
                    pick = output["text"].strip()
                    groups[r["world"]].append(
                        dict(
                            correct=pick == gold,
                            stop=output["stop"],
                            pick=pick if pick in (*"ABCDEFGH", "unknown") else None,
                        )
                    )
            report["oracle-bank"][condition] = summarize(groups)
        report["oracle-bank"]["optimization_seconds"] = sum(
            r["seconds"] for r in records
        )
    report["intermediate"] = {}
    for p in sorted((OUT / "intermediate").glob("*.json")):
        conditions = defaultdict(lambda: defaultdict(list))
        for r in read(p)["rows"]:
            conditions[r["condition"]][r["world"]].append(
                dict(r, correct=r["pick"] == r["gold"])
            )
        results = {}
        for condition, groups in conditions.items():
            records = [r for g in groups.values() for r in g]
            original = {
                key: [dict(r, correct=r["original_correct"]) for r in g]
                for key, g in groups.items()
            }
            results[condition] = dict(
                paired_with_original=paired(groups, original),
                follows_supplied=sum(r["pick"] == r["implied"] for r in records),
            )
        report["intermediate"][p.stem] = results
    report["self-steps"] = {}
    for p in sorted((OUT / "self-steps").glob("*.json")):
        rows = read(p)["rows"]
        by_depth = {}
        for label, depths in (
            ("one", {1}),
            ("two", {2}),
            ("three", {3}),
            ("composed", {2, 3}),
        ):
            groups = {"short": defaultdict(list), "stepwise": defaultdict(list)}
            for row in rows:
                if row["depth"] in depths:
                    groups[row["mode"]][row["world"]].append(row)
            by_depth[label] = dict(
                short=summarize(groups["short"]),
                stepwise=paired(groups["stepwise"], groups["short"]),
            )
        report["self-steps"][p.stem] = by_depth
    save(OUT / "outcomes.json", report)
    return report


if __name__ == "__main__":
    collect()
