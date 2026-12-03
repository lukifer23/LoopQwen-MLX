"""Compare a longer decode at the earlier release with additional training and short generation."""

import argparse
import math

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, OUT
from scripts.generalist_seed_comparison import retained_lineages
from scripts.generalist_trajectory_extension import FOLDER, macro_interval


def contrast(mode):
    early = f"trajectory-{mode}-12031-512-q8"
    late = f"trajectory-{mode}-12031-2048-q8"
    points = ((early, "thinking"), (early, "thinking-long"), (late, "thinking"))
    cohort = read(DATA / "development.json")
    keys = [r["id"] for r in cohort]
    if len(keys) != 224 or len(set(keys)) != len(keys):
        raise ValueError("Incomplete workload")
    _, lineages = retained_lineages(
        cohort, read(OUT / "source-exposure.json")["splits"]["development"]
    )
    inputs = {}
    matrices = []
    readings = []
    points_data = []
    for arm, proto in points:
        path = OUT / "scores/development" / proto / "batch-8" / (arm + ".json")
        card = read(path)
        audit = OUT / "content/development" / proto / (arm + ".json")
        screen = {r["id"]: r["screen"] for r in read(audit)["rows"]}
        story = OUT / "coqa/development" / proto / (arm + ".json")
        rs = read(story)["rows"]
        inputs.update({str(p): digest(p) for p in (path, audit, story)})
        if [r["id"] for r in card["rows"]] != keys:
            raise ValueError("Request order differs")
        values = np.array(
            [
                [r["primary"], screen.get(r["id"], r.get("strict_checker", False))]
                for r in card["rows"]
            ],
            int,
        )
        stories = {r["id"]: r for r in rs}
        if len(stories) != 32:
            raise ValueError("Incomplete story sources")
        readings.append(stories)
        matrices.append(values)
        points_data.append(
            {
                "arm": arm,
                "protocol": proto,
                "exact": int(values[:, 0].sum()),
                "screened": int(values[:, 1].sum()),
                "service_seconds": card["seconds"],
                "story_token_f1_percent": read(story)["percent"]["f1"],
                "story_caps": sum(r["capped"] for r in rs),
            }
        )
    fitfile = FOLDER / "matched-2048-fit.json"
    inputs[str(fitfile)] = digest(fitfile)
    fit = sum(
        r["seconds"] for r in read(fitfile)["extensions"][late.removesuffix("-q8")]
    )
    comps = {}
    for i, label in ((0, "early_short"), (1, "early_long")):
        new, old = matrices[2], matrices[i]
        d = new - old
        service_saving = (
            points_data[i]["service_seconds"] - points_data[2]["service_seconds"]
        )
        res = {
            "added_fit_seconds": fit,
            "saving_per_224_seconds": service_saving,
            "timing_crossing_224_request_workloads": fit / service_saving
            if service_saving > 0
            else None,
            "whole_workloads_at_timing_crossing": math.ceil(fit / service_saving)
            if service_saving > 0
            else None,
            "exact_and_screened_source_effects": dict(
                zip(("exact", "screened"), macro_interval(d, lineages), strict=True)
            ),
            "exact_rescues": int((d[:, 0] > 0).sum()),
            "exact_spoils": int((d[:, 0] < 0).sum()),
        }
        story_old = readings[i]
        story_new = readings[2]
        if story_old.keys() != story_new.keys():
            raise ValueError("Different paired stories")
        k = sorted(story_old)
        v = np.array([story_new[key]["f1"] - story_old[key]["f1"] for key in k])
        draws = np.random.default_rng(21715).choice(v, (20000, len(k))).mean(1)
        strata = {}
        for key, z in zip(k, v, strict=True):
            name = (
                ("capped" if story_old[key]["capped"] else "finished")
                + "-to-"
                + ("capped" if story_new[key]["capped"] else "finished")
            )
            counts = strata.setdefault(name, {"stories": 0, "sum_of_f1_change": 0.0})
            counts["stories"] += 1
            counts["sum_of_f1_change"] += float(z)
        res["story"] = {
            "mean_f1_change": float(v.mean()),
            "interval": np.quantile(draws, [0.025, 0.975]).tolist(),
            "observed_transitions": strata,
        }
        comps[label] = res
    save(
        FOLDER / ("training-or-decode-" + mode + ".json"),
        {
            "points": points_data,
            "comparisons": comps,
            "inputs": inputs,
            "scope": "Open development comparison; timing crossings amortize just the extra fit on identical repeated 224-request workloads. Accuracy and uncertainty reported separately. No equivalence margin was registered for these crossings.",
        },
    )
    print(points_data, comps["early_long"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("full", "answer"))
    contrast(p.parse_args().mode)
