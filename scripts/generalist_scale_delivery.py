"""Recount finished service deliveries with a blinded substantive grade for writing."""

import argparse

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_delivery_review import grades, suite
from scripts.generalist_direct_instruction_review import collect
from scripts.generalist_material import DATA
from scripts.generalist_operand_campaign import LONG
from scripts.generalist_operand_results import flags, paired_sources
from scripts.generalist_seed_comparison import retained_lineages
from scripts.generalist_service_scale_fit import FOLDER
from scripts.generalist_trajectory_extension import macro_interval


def report(first_order=False, modulation=False):
    arms, _, folder, design, labels = suite(False, not modulation, modulation)
    if first_order:
        arms = arms[:4]
    review = grades(labels)
    _, assignments, inputs = collect(arms, LONG)
    cases = read(DATA / "development.json")
    exposure = FOLDER / "source-exposure.json"
    kept, groups = retained_lineages(cases, read(exposure)["splits"]["development"])
    counts, outcomes = {}, {}
    for arm in arms:
        items = flags(arm, LONG)
        for key, r in items.items():
            if key in assignments[arm]:
                writing = assignments[arm][key]
                rid = writing["key"]
                complete = bool(rid and review[rid]["grade"] == "complete")
                strict = complete and writing["strict"]
            else:
                complete = strict = r["finished_content"]
            r["substantive"] = complete
            r["with_writing_constraints"] = strict
        counts[arm] = {
            k: sum(r[k] for r in items.values())
            for k in (
                "content",
                "finished_content",
                "substantive",
                "with_writing_constraints",
            )
        }
        outcomes[arm] = items
    measures = ("substantive", "with_writing_constraints")
    effects = {}
    for arm in arms[1:]:
        a, b = outcomes[arm], outcomes["base"]
        changes = np.array(
            [[int(a[r["id"]][m]) - int(b[r["id"]][m]) for m in measures] for r in cases]
        )
        screened = macro_interval(changes, groups)
        effects[arm] = {
            m: {
                "full": paired_sources([(a, b)], m),
                "exposure_screened": {
                    "requests": len(kept),
                    "groups": len(groups),
                    **screened[j],
                },
            }
            for j, m in enumerate(measures)
        }
    out = {
        "design": digest(design),
        "labels": digest(labels),
        "exposure": digest(exposure),
        "writing_inputs": inputs,
        "counts": counts,
        "paired_vs_base": effects,
        "scope": "Post hoc sensitivity on the open ordinary panel. Six families use the completed original content grade. The writing family requires the model-blinded substantive product grade, optionally intersected with the strict instruction checker. Qualifying for either sensitivity does not alter preregistered gates.",
    }
    save(folder / "finished-delivery.json", out)
    print(counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first-order", action="store_true")
    p.add_argument("--modulation", action="store_true")
    args = p.parse_args()
    report(args.first_order, args.modulation)
