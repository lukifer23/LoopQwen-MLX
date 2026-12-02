"""Rebuild A10 statistics and manuscript figure from all registered pairs."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from loopqwen.io import digest, read, save
from scripts.native_handoff import OUT, PANEL_SHA, SHA, rows

HISTORY = Path("docs/measurements/loopqwen-n1")
CONDS = ("full", "kv_only", "gdn_only", "none")


def historical():
    table = []
    for n in (3, 6, 12, 24):
        p = HISTORY / "measure" / "m3b" / f"N{n}.json"
        archive = read(p)
        records = archive["records"]
        for r in records:
            assert all(
                r["out"]["gdn_only"][a] == r["out"]["gdn_donor"][b]
                for a, b in [("a", "b"), ("b", "a")]
            )
        for condition in CONDS:
            k = sum(
                r["out"][condition][m] == r["gold"][m]
                for r in records
                for m in ("a", "b")
            )
            table.append(
                [
                    "exemplars",
                    "Base",
                    n,
                    condition,
                    k,
                    2 * len(records),
                    "parsed members",
                    digest(p),
                ]
            )
        for name, relative in [
            ("Base", "baseline-noE"),
            ("n1 main step 5000", "main"),
            ("shuffle step 800", "shuffle"),
        ]:
            p = HISTORY / "train" / relative / "summary.json"
            data = read(p)
            results = (
                data["results"]
                if name == "Base"
                else data["evals"]["5000" if relative == "main" else "800"]
            )
            for c in CONDS:
                value = results[str(n)][c]["own"] * 80
                if abs(value - round(value)) > 1e-8:
                    raise ValueError("non-integral archived count")
                table.append(
                    [
                        "no exemplars",
                        name,
                        n,
                        c,
                        round(value),
                        80,
                        "aggregate only",
                        digest(p),
                    ]
                )
    with (OUT / "historical.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "format",
                "checkpoint",
                "N",
                "cache",
                "correct",
                "members",
                "evidence",
                "source_sha256",
            ]
        )
        writer.writerows(table)


def ci(values):
    a = np.array(values)
    rng = np.random.default_rng(31027)
    draws = a[rng.integers(0, len(a), (10000, len(a)))].mean(axis=1)
    return [float(z) for z in np.quantile(draws, [0.025, 0.975])]


def analyze():
    matrix = {}
    conditions = {}
    sources = {}
    for split in ("confirmation", "replication"):
        for n in (6, 12, 24) if split == "confirmation" else (6,):
            groups = [r for r in rows() if r["split"] == split and r["n"] == n]
            arms = defaultdict(list)
            results = defaultdict(list)
            for group in groups:
                path = OUT / "groups" / (group["id"] + ".json")
                receipt = read(path)
                assert (
                    receipt["adapter"] == SHA
                    and receipt["id"] == group["id"]
                    and len(receipt["rows"]) == 40
                )
                sources[group["id"]] = digest(path)
                success = defaultdict(list)
                for r in receipt["rows"]:
                    pred = r["prediction"]
                    outcome = (
                        "own"
                        if r["exact"]
                        else "donor"
                        if r["query"] == 0
                        and pred["answer"] == group["gold"][1 - r["member"]]
                        else "neither"
                    )
                    odds = None
                    if r["forced_logp"]:
                        odds = (
                            r["forced_logp"][r["gold"]]
                            - r["forced_logp"][group["gold"][1 - r["member"]]]
                        )
                    key = (r["query"], r["reader"], r["condition"])
                    success[key].append(r["exact"])
                    results[key].append((outcome, odds, pred, r["digits"]))
                for key, values in success.items():
                    assert len(values) == 2
                    arms[key].append(np.mean(values))
            label = f"{split}-{n}"
            matrix[label] = {}
            conditions[label] = {}
            base = arms[0, "base", "base_writer"]
            for key, values in arms.items():
                query, reader, cond = key
                terms = results[key]
                summary = {
                    "members": len(terms),
                    "pairs": len(groups),
                    "pair_both": int(sum(v == 1 for v in values)),
                    "outcomes": dict(Counter(z[0] for z in terms)),
                    "digits": sum(z[3] for z in terms),
                    "digit_total": 4 * len(terms),
                    "stops": dict(Counter(z[2]["stop"] for z in terms)),
                    "malformed": sum(z[2]["malformed"] for z in terms),
                    "conflicting": sum(z[2]["conflicting"] for z in terms),
                }
                if query == 0:
                    group_odds = np.array([z[1] for z in terms]).reshape(len(groups), 2).mean(axis=1)
                    summary["mean_own_minus_donor_logp"] = float(group_odds.mean())
                    summary["paired_log_odds_ci"] = ci(group_odds)
                conditions[label][f"{query}/{reader}/{cond}"] = summary
                if query == 0 and cond.endswith("_writer"):
                    matrix[label][cond.split("_")[0] + "->" + reader] = {
                        "correct": sum(z[0] == "own" for z in terms),
                        "total": len(terms),
                        "acc": float(np.mean(values)),
                        "ci": ci(values),
                        "delta_ci": ci(np.array(values) - base),
                    }
    save(
        OUT / "analysis.json",
        {
            "matrix": matrix,
            "conditions": conditions,
            "item_sources": sources,
            "adapter": SHA,
            "panel": PANEL_SHA,
        },
    )
    return matrix


def figure(matrix):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(8, 3.2), layout="constrained", sharey=True)
    for ax, n in zip(axes, (6, 12, 24)):
        data = matrix[f"confirmation-{n}"]
        keys = [
            name + "->" + reader
            for name in ("base", "tuned")
            for reader in ("base", "tuned")
        ]
        vals = np.array([data[k]["acc"] for k in keys]).reshape(2, 2)
        ax.imshow(vals, cmap="Blues", vmin=0, vmax=1)
        for i, k in enumerate(keys):
            d = data[k]
            ax.text(
                i % 2,
                i // 2,
                f"{d['correct']}/{d['total']}",
                ha="center",
                va="center",
                color="white" if d["acc"] > 0.52 else "black",
            )
        ax.set(
            xticks=[0, 1],
            xticklabels=["Base", "Tuned"],
            yticks=[0, 1],
            yticklabels=["Base", "Tuned"],
            title=f"{n} facts",
            xlabel="Suffix reader",
        )
    axes[0].set_ylabel("Prefix writer")
    fig.savefig("paper/loopqwen-v3/fig-native-handoff.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    historical()
    figure(analyze())
