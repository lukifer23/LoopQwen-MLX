"""Rebuild the serving, uncertainty and intervention figures using raw pilot records."""

from collections import Counter, defaultdict
import re
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from loopqwen.io import read, save
from scripts.procedure_layout import OUT
from scripts.procedure_report import FIG, bank_results


def bootstrap(rows):
    grouped = defaultdict(list)
    for group, value in rows:
        grouped[group].append(value)
    totals = np.array([sum(v) for v in grouped.values()])
    sizes = np.array([len(v) for v in grouped.values()])
    sample = np.random.default_rng(81423).integers(
        len(totals), size=(10000, len(totals))
    )
    return np.quantile(
        totals[sample].sum(1) / sizes[sample].sum(1), [0.025, 0.975]
    ).tolist()


def routes():
    rs = read(OUT / "routing-dev-summary.json")["rows"]
    out = {}
    for method in rs[0]["picks"]:
        pairs = [
            (
                r["group"],
                int(r["picks"][method] == r["gold"])
                - int(r["picks"]["answer"] == r["gold"]),
            )
            for r in rs
        ]
        out[method] = dict(
            difference=sum(v for _, v in pairs) / len(pairs), interval=bootstrap(pairs)
        )
    return out


def serving():
    modes = ("full", "quantized-kv", "gdn", "tokens", "bm25", "notes", "bank", "keyed")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    report = {}
    for name in modes:
        episodes = [read(OUT / "serving" / f"{name}-{e}.json") for e in (0, 1)]
        series = []
        for q in (1, 4, 16, 64):
            selected = [r for e in episodes for r in e["rows"][:q]]
            setup = sum(e["build_seconds"] + e["restore_seconds"] for e in episodes)
            service = setup + sum(x["seconds"] for x in selected)
            series.append(
                dict(
                    q=q,
                    success=sum(x["correct"] for x in selected),
                    n=len(selected),
                    seconds=service,
                    seconds_per_query=service / len(selected),
                    upfront=setup,
                    serial=sum(e["serialized_bytes"] for e in episodes),
                    tensor_bytes=sum(e["history_tensor_bytes"] for e in episodes),
                    p50=float(np.median([x["seconds"] for x in selected])),
                    p95=float(np.percentile([x["seconds"] for x in selected], 95)),
                )
            )
        report[name] = series
        ys = [v["seconds_per_query"] * 1000 for v in series]
        (line,) = axes[0].plot([1, 4, 16, 64], ys, label=name, marker="o", ms=3)
        axes[1].plot(
            [1, 4, 16, 64],
            [v["success"] / v["n"] for v in series],
            color=line.get_color(),
            marker="o",
            ms=3,
        )
        axes[2].scatter(series[-1]["serial"], ys[-1], color=line.get_color())
    for ax in axes[:2]:
        ax.set_xscale("log", base=4)
        ax.set_xticks([1, 4, 16, 64], ["1", "4", "16", "64"])
        ax.set_xlabel("Queries per edition")
    axes[0].set(yscale="log", ylabel="End-to-end ms / query")
    axes[1].set(ylabel="Strict answer accuracy", ylim=(-0.05, 1.05))
    axes[2].set(
        xscale="log",
        yscale="log",
        xlabel="Two serialized editions (bytes)",
        ylabel="ms / query at Q=64",
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8
    )
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(FIG / "frontier.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

    # Compute a conditional break-even against a baseline also allowed to keep its cache.
    # Use actual marginal means, not amortized Q=1 timings.
    def terms(name):
        a = report[name][-1]
        return a["upfront"] / 2, (a["seconds"] - a["upfront"]) / a["n"]

    base_fix, base_unit = terms("full")
    break_even = {}
    for name in modes:
        fix, unit = terms(name)
        saving = base_unit - unit
        break_even[name] = dict(
            marginal_saving_seconds=saving,
            upfront_delta_seconds=fix - base_fix,
            q=max(0, (fix - base_fix) / saving) if saving > 0 else None,
        )
    save(
        OUT / "frontier.json",
        dict(
            systems=report,
            relative_to_cached_full=break_even,
            workload="One source lineage, two editions, 64 actual alternating asks per edition; service includes each upfront build/save/restore.",
        ),
    )
    return report


def interventions():
    banks = bank_results()
    labels = ["own", "donor", "zero", "permute", "unrelated"]
    fig, grid = plt.subplots(2, 2, figsize=(8.5, 5.8))
    axes = grid.flat
    x = np.arange(len(labels))
    for i, arm in enumerate(("answer", "paired", "basis-paired")):
        axes[1].bar(
            x + (i - 1) * 0.25,
            [banks[arm][m]["correct"] / banks[arm][m]["n"] for m in labels],
            0.25,
            label=arm,
        )
    axes[1].set(
        xticks=x,
        xticklabels=labels,
        ylabel="Fraction correct, 64 answers",
        ylim=(0, 1),
        title="Saved bank",
    )
    axes[1].tick_params(axis="x", rotation=24)
    axes[1].legend(fontsize=7)
    rules = read(OUT / "rule-behavior.json")["evaluation"]["models"]
    for i, arm in enumerate(("r1", "k1", "w2")):
        buckets = ["affected", "unchanged"]
        axes[0].bar(
            np.arange(2) + (i - 1) * 0.25,
            [rules[arm][k]["both_correct"] / rules[arm][k]["pairs"] for k in buckets],
            0.25,
            label=arm,
        )
    axes[0].set(
        xticks=[0, 1],
        xticklabels=["affected", "unchanged"],
        ylim=(0, 1),
        ylabel="Both editions correct, 64 pairs",
        title="Source clause edit",
    )
    axes[0].legend(fontsize=7)
    stages = [
        "retrieval",
        "gold-passage",
        "gold-operands",
        "verified-call",
        "wrong-return",
    ]
    for i, arm in enumerate(("base", "conversion-ordinary", "conversion-mix")):
        path = OUT / "tool-boundaries" / (arm + ".json")
        if not path.exists():
            continue
        rows = read(path)["rows"]
        ys = [np.mean([r["correct"] for r in rows if r["mode"] == k]) for k in stages]
        axes[2].plot(range(len(stages)), ys, marker=["o", "+", "x"][i], label=arm)
    axes[2].set(
        xticks=range(len(stages)),
        xticklabels=["retrieved", "passage", "operands", "true return", "false return"],
        ylim=(-0.04, 1.04),
        ylabel="Fraction correct, 6 editions",
        title="Tool intervention",
    )
    axes[2].tick_params(axis="x", rotation=28)
    axes[2].legend(fontsize=7)
    for i, arm in enumerate(("base", "k1")):
        rows = read(OUT / "intermediate" / (arm + ".json"))["rows"]
        actual = [r for r in rows if r["condition"] == "verified"]
        wrong = [r for r in rows if r["condition"] == "wrong"]
        rates = [
            np.mean([r["original_correct"] for r in actual]),
            np.mean([r["pick"] == r["gold"] for r in actual]),
            np.mean([r["pick"] == r["gold"] for r in wrong]),
        ]
        axes[3].bar(np.arange(3) + (i - 0.5) * 0.32, rates, 0.32, label=arm)
    axes[3].set(
        xticks=range(3),
        xticklabels=["two operations", "true station", "false station"],
        ylim=(0, 1.04),
        ylabel="Fraction correct, 64 answers",
        title="Intermediate station",
    )
    axes[3].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(
        FIG / "interventions.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


def capability():
    result = {}
    for folder in sorted((OUT / "transfer").iterdir()):
        arm = {}
        for p in sorted(folder.glob("*.json")):
            rows = read(p)["rows"]
            groups = defaultdict(list)
            for r in rows:
                groups[r["world"]].append(r["correct"])
            comparator = read(OUT / "transfer" / "base" / p.name)["rows"]
            base = {(r["world"], r["edition"], r["query"]): r for r in comparator}
            paired = []
            events = Counter()
            patterns = {
                "dials": r"[a-h]|unknown",
                "new-facts": r"\d+",
                "sqlite": r"-?\d+",
                "policy": r"accept|decline",
                "gsm8k-thinking": r"-?\d+(?:\.\d+)?",
            }
            malformed = abstained = 0
            baseline_groups = defaultdict(list)
            for row in rows:
                key = (row["world"], row["edition"], row["query"])
                original = base[key]
                if original["gold"] != row["gold"]:
                    raise ValueError((p, key))
                old = original["correct"]
                new = row["correct"]
                events["rescued"] += new and not old
                events["spoiled"] += old and not new
                events["both_wrong"] += not new and not old
                events["both_correct"] += new and old
                paired.append((row["world"], int(new) - int(old)))
                baseline_groups[row["world"]].append(old)
                final = row["delivered"].lower().strip().rstrip(".")
                if p.stem == "gsm8k-thinking":
                    lines = final.splitlines()
                    final = lines[-1].strip().replace(",", "") if lines else ""
                malformed += re.fullmatch(patterns[p.stem], final) is None
                abstained += final == "unknown"
            arm[p.stem] = dict(
                correct=sum(x["correct"] for x in rows),
                n=len(rows),
                complete=sum(all(x) for x in groups.values()),
                worlds=len(groups),
                malformed_diagnostic=malformed,
                abstained=abstained,
                aligned_with_base=dict(
                    **events,
                    paired_world_interval=bootstrap(paired),
                    complete_rescued=sum(
                        all(v) and not all(baseline_groups[k])
                        for k, v in groups.items()
                    ),
                    complete_spoiled=sum(
                        not all(v) and all(baseline_groups[k])
                        for k, v in groups.items()
                    ),
                ),
                capped=sum(x["stop"] == "length" for x in rows),
                seconds=sum(x["seconds"] for x in rows),
            )
        result[folder.name] = arm
    retention = {}
    for p in sorted((OUT / "retention").glob("*.json")):
        rs = read(p)["rows"]
        stats = defaultdict(Counter)
        for r in rs:
            c = stats[r["key"].split("/")[0]]
            c["n"] += 1
            c["correct"] += r["correct"]
        retention[p.stem] = stats
    prose = {}
    for p in sorted((OUT / "prose").glob("*.json")):
        rows = read(p)["rows"]
        prose[p.stem] = dict(
            books=len(rows),
            target_tokens=sum(r["target_tokens"] for r in rows),
            nats_per_target=sum(r["target_tokens"] * r["target_nll"] for r in rows)
            / sum(r["target_tokens"] for r in rows),
            generated_tokens=sum(len(r["ids"]) for r in rows),
        )
    save(
        OUT / "capability.json",
        dict(transfer=result, retention=retention, routing=routes(), prose=prose),
    )


if __name__ == "__main__":
    capability()
    serving()
    interventions()
