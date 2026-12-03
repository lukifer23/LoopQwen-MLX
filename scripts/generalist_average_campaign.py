"""Compare a fixed average, each of its learned parents, and untreated Base."""

import argparse
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_campaign import commands
from scripts.generalist_material import OUT
from scripts.generalist_release_cost import average_cost
from scripts.generalist_select import evidence
from scripts.generalist_weight_average import HORIZONS, merge, names


def campaign(stage):
    parents, tag = names(stage)
    derived = merge(stage)
    average_cost(stage)
    result = OUT / "weight-average" / (tag + "-development.json")
    if result.exists():
        prior = read(result)
        if prior["weights"] != derived["sha256"] or any(
            digest(Path(k)) != v for k, v in prior["measurement_hashes"].items()
        ):
            raise ValueError("Published averaging measurements changed")
        return
    run, grade = commands(
        Path("outputs/generalist-weight-average") / tag,
        OUT / "campaign" / (tag + ".json"),
    )
    arm = tag + "-q8"
    grade(arm)
    run("compare", arm, "development")
    retain = OUT / "retention" / (arm + ".json")
    if not retain.exists() or read(retain).get("weights") != derived["sha256"]:
        run("retention", arm)
    run("retention_effects", arm, "base")
    comparisons = {}
    detailed = {}
    family_dir = OUT / "comparison/development/thinking"
    for parent in parents:
        control = parent + "-q8"
        parents_score = (
            OUT / "scores/development/thinking/batch-8" / (control + ".json")
        )
        # The later stage can be fitted before the original campaign serves its last parent.
        if not parents_score.exists():
            print(
                "Saved derived generations; awaiting completed parent",
                control,
                flush=True,
            )
            return
        run("compare", arm, "development", "--control", control)
        source = family_dir / (arm + "-vs-" + control + ".json")
        detailed[str(source)] = digest(source)
        detailed[str(parents_score)] = digest(parents_score)
        comparisons[control] = (read(parents_score)["macro"], read(source)["primary"])
    higher = max(comparisons, key=lambda k: comparisons[k][0])
    test = comparisons[higher][1]
    main = evidence(arm)
    screen = read(family_dir / (arm + ".json"))["screen"]
    hashes = dict(main["measurement_hashes"])
    hashes.update(detailed)
    save(
        result,
        {
            "weights": derived["sha256"],
            "stronger_parent": higher,
            "within_stage_gain": test["macro_gain"],
            "within_stage_interval": test["interval"],
            "within_stage_pass": test["macro_gain"] >= 0.05
            and test["interval"][0] > 0
            and min(r["gain"] for r in test["families"].values()) >= -0.03
            and main["prose_ok"],
            "original_development": main,
            "original_content_pass": screen["quality_threshold"],
            "measurement_hashes": hashes,
            "scope": "Single derived model, two fitted parents, open development.",
        },
    )
    print(read(result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=HORIZONS)
    campaign(cli.parse_args().stage)
