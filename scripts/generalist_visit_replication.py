"""Run the two schedule interventions at independently trained weights."""

import argparse
from pathlib import Path

from loopqwen.io import read, save
from scripts.generalist_campaign import commands
from scripts.generalist_material import OUT
from scripts.generalist_visit_outputs import audit


def run_stage(stage):
    horizon = 4096 if stage == "distilled" else 2048
    arm = f"{stage}-28019-{horizon}-q8"
    run, grade = commands(
        Path("outputs/generalist-visit-replication") / stage,
        OUT / "campaign" / f"visit-replication-{stage}.json",
    )
    folder = OUT / "comparison/development/thinking"
    if stage == "distilled":
        grade(arm)
        run("compare", arm, "development")
        run("seed_comparison", arm.replace("-28019-", "-12031-"), arm)
    elif not (folder / (arm + ".json")).exists():
        raise ValueError("The selected preference-model comparison must be complete")
    grade(arm + "-once")
    run("compare", arm, "development", "--control", arm + "-once")
    audit(arm)
    if stage == "preference":
        run("visit_interaction", "--seed", 28019)
        both = {}
        for seed in (12031, 28019):
            suffix = "" if seed == 12031 else f"-{seed}"
            both[seed] = read(folder / f"visit-training-interaction{suffix}.json")
        measures = {}
        for name, steps in (("distilled", 4096), ("preference", 2048)):
            stage_data = {}
            for seed in both:
                arm = f"{name}-{seed}-{steps}-q8"
                evidence = read(folder / (arm + "-vs-" + arm + "-once.json"))
                stage_data[seed] = {
                    "gain": evidence["primary"]["macro_gain"],
                    "interval": evidence["primary"]["interval"],
                }
            measures[name] = {
                "seeds": stage_data,
                "replicated_material_visit_gain": all(
                    x["gain"] >= 0.05 and x["interval"][0] > 0
                    for x in stage_data.values()
                ),
            }
        save(
            OUT / "replication/visit-interaction.json",
            {
                "seeds": both,
                "both_interaction_upper_bounds_negative": all(
                    x["paired_family_stratified_95pct"][0][1] < 0 for x in both.values()
                ),
                "visit_effects": measures,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("distilled", "preference"))
    run_stage(cli.parse_args().stage)
