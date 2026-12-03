"""Estimate the change in the effect of an extra attention visit after preference fitting."""

import argparse

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_material import OUT


def main(seed=12031, across_seeds=None):
    names = [f"distilled-{seed}-4096-q8", f"preference-{seed}-2048-q8"]
    if across_seeds:
        steps = 4096 if across_seeds == "distilled" else 2048
        names = [f"{across_seeds}-{s}-{steps}-q8" for s in (12031, 28019)]
    cells = []
    sources = {}
    reference = None
    for name in names:
        for suffix in ("-once", ""):
            arm = name + suffix
            score = OUT / "scores/development/thinking/batch-8" / (arm + ".json")
            content = OUT / "content/development/thinking" / (arm + ".json")
            sources[arm] = {"scores": digest(score), "content": digest(content)}
            rows = read(score)["rows"]
            audit = read(content)["rows"]
            outcomes = {r["id"]: r["screen"] for r in audit}
            ids = {r["id"]: (r["family"], r["group"]) for r in rows}
            if (
                len(ids) != len(rows)
                or len(outcomes) != len(audit)
                or outcomes.keys()
                != {r["id"] for r in rows if r["family"] != "instruction-following"}
            ):
                raise ValueError("Missing or duplicate enrolled request")
            if reference is None:
                reference = ids
            if ids != reference or len(set(ids.values())) != len(ids):
                raise ValueError(
                    "The four schedules must preserve independent source groups"
                )
            cells.append(
                {
                    r["id"]: (
                        int(r["primary"]),
                        int(
                            r["strict_checker"]
                            if r["family"] == "instruction-following"
                            else outcomes[r["id"]]
                        ),
                    )
                    for r in rows
                }
            )

    rng = np.random.default_rng(60279)
    draws = []
    totals = []
    means = []
    mean_draws = []
    signed = []
    for family in sorted({f for f, _ in reference.values()}):
        keys = sorted(k for k, (f, _) in reference.items() if f == family)
        x = np.array([[c[k] for k in keys] for c in cells])
        interaction = (x[3] - x[2]) - (x[1] - x[0])
        sampled = rng.integers(len(keys), size=(10000, len(keys)))
        draws.append(interaction[sampled].mean(axis=1))
        if across_seeds:
            average = ((x[3] - x[2]) + (x[1] - x[0])) / 2
            means.append(average.mean(axis=0))
            mean_draws.append(average[sampled].mean(axis=1))
        totals.append(x.sum(axis=1))
        signed.append(interaction.mean(axis=0))
    result = {
        "scope": "Open development, fixed training seed, one enrolled request per family/source group",
        "formula": "(preference repeated - preference once) - (distilled repeated - distilled once)",
        "arm_order": list(sources),
        "metric_order": ["completed_exact", "visible_content_screen"],
        "group_count": len(reference),
        "inputs": sources,
        "cell_counts": np.sum(totals, axis=0).tolist(),
        "interaction": np.mean(signed, axis=0).tolist(),
        "paired_family_stratified_95pct": np.quantile(
            np.mean(draws, axis=0), [0.025, 0.975], axis=0
        ).T.tolist(),
        "source_bootstrap_replicates": 10000,
        "bootstrap_seed": 60279,
    }
    suffix = "" if seed == 12031 else f"-{seed}"
    filename = f"visit-training-interaction{suffix}.json"
    if across_seeds:
        filename = f"visit-seed-interaction-{across_seeds}.json"
        result.update(
            scope="Open development, conditional on the two fixed fitted seeds; resample each source jointly.",
            formula="(second seed repeated - once) - (first seed repeated - once)",
            mean_visit_effect=np.mean(means, axis=0).tolist(),
            mean_visit_effect_95pct=np.quantile(
                np.mean(mean_draws, axis=0), [0.025, 0.975], axis=0
            ).T.tolist(),
        )
    save(OUT / "comparison/development/thinking" / filename, result)
    print(
        result["cell_counts"],
        result["interaction"],
        result["paired_family_stratified_95pct"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--across-seeds", choices=("distilled", "preference"))
    group.add_argument("--seed", type=int, choices=(12031, 28019), default=12031)
    main(**vars(cli.parse_args()))
