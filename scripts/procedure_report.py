"""Regenerate open development tables and figures from request and world records."""

from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from loopqwen.io import read, save
from scripts.procedure_layout import ROOT, OUT
from scripts.procedure_layout import SCHEDULES

FIG = Path("paper/procedure")


def decisions():
    panel = read(ROOT / "development.json")
    result = {}
    examples = {}
    for directory in sorted((OUT / "predictions").iterdir()):
        arm = directory.name
        for w, r in SCHEDULES if arm == "recurrent-192" else [(1, 1)]:
            groups = {}
            stats = defaultdict(Counter)
            costs = []
            queries = []
            for world in panel:
                z = read(directory / (world["id"] + ".json"))
                rows = [x for x in z["results"] if (x["w"], x["r"]) == (w, r)]
                if len(rows) != 4 or {(x["edition"], x["question"]) for x in rows} != {
                    (0, 0),
                    (0, 1),
                    (1, 0),
                    (1, 1),
                }:
                    raise ValueError(world["id"])
                stats_row = stats[world["family"]]
                success = all(x["correct"] for x in rows)
                stats_row["n_group"] += 1
                stats_row["groups"] += success
                stats_row["n_answers"] += 4
                stats_row["correct"] += sum(x["correct"] for x in rows)
                stats_row["malformed"] += sum(x["pick"] is None for x in rows)
                stats_row["abstained"] += sum(x["pick"] == "unknown" for x in rows)
                stats_row["cap"] += sum(x["stop"] == "length" for x in rows)
                groups[world["id"]] = success
                if world["family"] == "single":
                    costs.append(
                        sum(x["write_seconds"] for x in rows if x["question"] == 0)
                        + sum(x["seconds"] for x in rows)
                    )
                    queries.extend(x["seconds"] for x in rows)
                    examples.setdefault(world["id"], {})[f"{arm}/{w}{r}"] = [
                        x["pick"] for x in rows
                    ]
            result[f"{arm}/{w}{r}"] = dict(
                by_family=stats,
                complete=groups,
                seconds_32_groups=sum(costs),
                query_p50=float(np.median(queries)),
                query_p95=float(np.percentile(queries, 95)),
            )
    keys = [w["id"] for w in panel if w["family"] == "single"]
    rng = np.random.default_rng(5181)
    samples = rng.integers(len(keys), size=(10000, len(keys)))
    for data in result.values():
        a = np.array([data["complete"][k] for k in keys], int)
        b = np.array([result["twin-192/11"]["complete"][k] for k in keys], int)
        diff = (a - b)[samples].mean(axis=1)
        data["vs_twin"] = dict(
            rescued=int(sum(a > b)),
            spoiled=int(sum(a < b)),
            both_wrong=int(sum((a + b) == 0)),
            descriptive_bootstrap_interval=np.quantile(diff, [0.025, 0.975]).tolist(),
            degenerate=bool(np.all(a == b)),
        )
    save(OUT / "decision-results.json", result)
    return result


def bank_results():
    panel = read(ROOT / "development.json")[:16]
    result = {}
    for arm in ("answer", "paired", "basis-paired", "operands-paired"):
        path = OUT / "bank-read" / arm
        if not path.exists() or len(list(path.glob("*.json"))) != len(panel):
            continue
        stats = defaultdict(Counter)
        for i, w in enumerate(panel):
            groups = defaultdict(list)
            for p in read(path / f"{i:02}.json"):
                m = p["mode"]
                e, q = p["edition"], p["query"]
                gold = w["answers"][e][q]
                correct = p["text"].strip() == gold
                groups[m].append(correct)
                stats[m]["n"] += 1
                stats[m]["correct"] += correct
                stats[m]["donor_gold"] += p["text"].strip() == w["answers"][1 - e][q]
                stats[m]["malformed"] += p["text"].strip() not in list("ABCDEFGH") + [
                    "unknown"
                ]
                stats[m]["query_seconds"] += p["seconds"]
            for m, flags in groups.items():
                if len(flags) != 4:
                    raise ValueError(w["id"])
                stats[m]["complete"] += all(flags)
        result[arm] = stats
    if result:
        save(OUT / "bank-results.json", result)
    return result


def figures(res, banks):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    dials = {}
    for w, r in SCHEDULES:
        observed = res[f"recurrent-192/{w}{r}"]
        dials[f"{w}{r}"] = dict(
            complete=observed["by_family"]["single"]["groups"],
            worlds=32,
            seconds=observed["seconds_32_groups"],
        )
    panels = {"Dial amendments": dials}
    root = OUT / "rules-crossings"
    if all((root / (tag + ".json")).exists() for tag in ("11", "12", "22")):
        rules = {}
        for w, r in SCHEDULES:
            tag = f"{w}{r}"
            data = (
                read(OUT / "rules-eval" / "w2.json")
                if tag == "21"
                else read(root / (tag + ".json"))["rows"]
            )
            cost = sum(
                sum(
                    x["seconds"] + (x["write_seconds"] if x["query"] == 0 else 0)
                    for x in world["results"]
                )
                for world in data
            )
            rules[tag] = dict(
                complete=sum(v["complete"] for v in data),
                worlds=len(data),
                seconds=cost,
            )
        panels["Local rulebooks"] = rules
    save(OUT / "schedule-matrices.json", panels)
    fig, axes = plt.subplots(
        1, len(panels), figsize=(4 * len(panels), 3.3), squeeze=False
    )
    for ax, (label, panel) in zip(axes[0], panels.items(), strict=True):
        matrix = np.array(
            [
                [
                    panel[f"{w}{r}"]["seconds"] / panel[f"{w}{r}"]["worlds"]
                    for r in (1, 2)
                ]
                for w in (1, 2)
            ]
        )
        ax.imshow(matrix, cmap="Blues", vmin=0)
        for i in range(2):
            for j in range(2):
                stat = panel[f"{i + 1}{j + 1}"]
                ax.text(
                    j,
                    i,
                    f"{stat['complete']}/{stat['worlds']} groups\n{matrix[i, j]:.3f} s/group",
                    ha="center",
                    va="center",
                    color="white",
                )
        ax.set(
            title=label,
            xticks=[0, 1],
            xticklabels=["Reader 1", "Reader 2"],
            yticks=[0, 1],
            yticklabels=["Writer 1", "Writer 2"],
        )
    fig.tight_layout()
    fig.savefig(FIG / "crossings.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    routes = read(OUT / "routing-dev-summary.json")["summary"]
    modes = ["retry", "workpad", "trace", "first", "full", "executable"]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), sharey=True)
    for d, ax in zip((2, 3, 4), axes):
        ax.barh(
            modes,
            [routes[f"{d}/{m}"]["rescued"] for m in modes],
            color="#26715c",
            label="Rescued",
        )
        ax.barh(
            modes,
            [-routes[f"{d}/{m}"]["spoiled"] for m in modes],
            color="#a74835",
            label="Spoiled",
        )
        ax.axvline(0, color="black", lw=0.7)
        ax.set(title=f"{d} moves", xlabel="Requests")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "rescues.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    result = decisions()
    bank = bank_results()
    figures(result, bank)
