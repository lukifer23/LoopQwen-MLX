"""Audit whole-update replay from receipts and forecast the investigated training paths."""

from collections import defaultdict
from statistics import median

from loopqwen.io import read, save
from scripts.native_pair_probe import CONFIG, OUT


def forecast(by, cfg):
    med = {str(s): median(v) for s, v in by.items()}
    # Stage one had no dedicated timing; interpolate adjacent short stages.
    med["1"] = (med["0"] + med["2"]) / 2
    bounds = cfg["production_stage_last_updates_proposed"]
    early = sum(
        (end - (bounds[k - 1] if k else 0)) * med[str(k)]
        for k, end in enumerate(bounds[:-1])
    )
    late = bounds[-1] - bounds[-2]
    return {
        "measured_update_seconds": med,
        "estimated_update_seconds_mixed_late": early
        + late * sum(med[str(s)] for s in (4, 5, 6)) / 3,
        "estimated_update_seconds_all_twelve_late": early + late * med["6"],
    }


def main():
    c = read(OUT / "continuous-0-12.json")
    i = read(OUT / "interrupted-0-6.json")
    j = read(OUT / "interrupted-6-12.json")
    t = read(OUT / "twin-0-12.json")
    cfg = read(CONFIG)
    xs, ys = c["audit"], i["audit"] + j["audit"]
    assert c["init"] == i["init"] == j["init"] == t["init"]
    assert all(
        a["episodes"] == b["episodes"] == d["episodes"]
        for a, b, d in zip(xs, ys, t["audit"], strict=True)
    )
    assert all(
        a["next_episode_ids"] == b["next_episode_ids"]
        for a, b in zip(xs, ys)
        if "next_episode_ids" in a
    )
    stage_cost = {}
    reference_cost = {}
    for tag, run in (("mixed", c), ("twin", t)):
        by = defaultdict(list)
        for row in run["audit"]:
            by[row["episodes"][0]["stage"]].append(row["seconds"]["update"])
        stage_cost[tag] = forecast(by, cfg)
        by = defaultdict(list)
        price = read(OUT / "investigation" / f"reference-price-{tag}-0.json")
        for row in price["records"]:
            by[row["stage"]].append(row["seconds"])
        reference_cost[tag] = forecast(by, cfg)
    result = {
        "initial_tensor_sha": c["init"],
        "same_episode_ids": True,
        "next_episode_ids_equal": True,
        "same_loss_by_update": [a["losses"] == b["losses"] for a, b in zip(xs, ys)],
        "native_exact": all(
            a["adapter"] == b["adapter"]
            and a["optimizer"] == b["optimizer"]
            and a["eval"] == b["eval"]
            for a, b in zip(xs, ys)
            if "adapter" in a
        ),
        "eval_ids_equal_at_12": xs[-1]["eval"] == ys[-1]["eval"],
        "updates_per_invocation": [
            c["invocation_updates"],
            i["invocation_updates"],
            j["invocation_updates"],
            t["invocation_updates"],
        ],
        "native_stage_estimates": stage_cost,
        "reference_stage_estimates": reference_cost,
        "probe_budget": cfg["max_probe_worker_seconds"],
        "pair_budget": cfg["max_pair_seconds"],
    }
    inv = OUT / "investigation"
    for name in ("native-parent", "reference"):
        paths = (
            [inv / f"{name}-{i}.json" for i in (0, 1)]
            if name == "native-parent"
            else [inv / f"reference-{part}-0.json" for part in ("continuous", "resume")]
        )
        if all(p.is_file() for p in paths):
            a, b = [read(p)["records"][-1] for p in paths]
            result[name] = {
                k: a[k] == b[k]
                for k in [
                    "episodes",
                    "losses",
                    "rolling_loss",
                    "gradient",
                    "optimizer",
                    "adapters",
                    "next_ids",
                    "eval",
                ]
            }
            result[name]["update_seconds"] = [a["seconds"], b["seconds"]]
    pair_seconds = sum(
        arm["estimated_update_seconds_mixed_late"] for arm in reference_cost.values()
    )
    result["reference_pair_training_seconds"] = pair_seconds
    if pair_seconds > cfg["max_pair_seconds"]:
        result["dispatch"] = "deferred: reference training alone exceeds all-in budget"
    else:
        result["dispatch"] = "requires full price including minimum evaluation and controls"
    save(OUT / "decision.json", result)


if __name__ == "__main__":
    main()
