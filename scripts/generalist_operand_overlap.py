"""Audit new fit exposure and recompute ordinary effects on previously screened lineages."""

import argparse
from collections import Counter

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import PANEL
from scripts.generalist_material import DATA, OUT
from scripts.generalist_operand_campaign import LONG
from scripts.generalist_operand_data import ARMS, FOLDER, TRAIN
from scripts.generalist_operand_results import flags
from scripts.generalist_seed_comparison import retained_lineages
from scripts.generalist_trajectory_extension import macro_interval

PIN = FOLDER / "source-audit.json"


def audit():
    fits = read(TRAIN)
    prompts = {tuple(r["compact"]) for r in fits}
    panels = {}
    for k in (
        "development",
        "calendar-handoff",
        "calculator-exhibits",
        "calculator-tatqa",
        "report-context",
    ):
        p = DATA / (k + ".json")
        rows = read(p)
        panels[k] = {
            "source": digest(p),
            "requests": len(rows),
            "identical_fit_prompt_ids": sum(
                tuple(r["prompt_ids"]) in prompts for r in rows
            ),
        }
    train = {r["source"] for r in fits if r["family"] == "edited-report"}
    service = {r["id"] for r in read(PANEL)["worlds"]}
    finance = {}
    for n, key in ((1, "issuer"), (2, "filing"), (3, "page_request")):
        a, b = [{"/".join(k.split("/")[:n]) for k in ss} for ss in (train, service)]
        finance[key] = {"training": len(a), "service": len(b), "overlap": sorted(a & b)}
    prev = OUT / "source-exposure.json"
    keep, groups = retained_lineages(
        read(DATA / "development.json"), read(prev)["splits"]["development"]
    )
    save(
        PIN,
        {
            "fit": digest(TRAIN),
            "public_panels": panels,
            "finqa": finance,
            "sources_per_training_family": {
                k: len({r["source"] for r in fits if r["family"] == k})
                for k in sorted({r["family"] for r in fits})
            },
            "previous_exposure": digest(prev),
            "retained_ordinary_requests": len(keep),
            "retained_ordinary_lineages": Counter(f for f, _ in groups),
            "scope": "Identical token sequences are checked against this continuation. Issuer intersections use the 128 training FinQA pages. The earlier encounter audit also checks chapter and issuer-year lineages. These checks do not enumerate pretraining exposure.",
        },
    )


def lineage_results(readers):
    cases = read(DATA / "development.json")
    previous = read(OUT / "source-exposure.json")["splits"]["development"]
    keep, groups = retained_lineages(cases, previous)
    base = flags("base", LONG)
    arms = {}
    for arm in readers:
        a = flags(arm, LONG)
        # macro_interval resamples independent groups in strata of family and then
        # weights families equally. A company appearing in two years gets one vote.
        values = np.array(
            [
                [
                    int(a[r["id"]][m]) - int(base[r["id"]][m])
                    for m in ("exact", "content")
                ]
                for r in cases
            ]
        )
        estimates = macro_interval(values, groups)
        arms[arm] = dict(zip(("strict", "content"), estimates, strict=True))
    return {"requests": len(keep), "lineages": len(groups), "vs_base": arms}


def sensitivity(scale=False):
    if scale:
        from scripts import generalist_service_scale_fit as study

        fitted = [a for a in study.ARMS if (study.FOLDER / (a + ".json")).exists()]
        if not fitted:
            raise ValueError("No graded scaled reader")
        save(
            study.FOLDER / "lineage-sensitivity.json",
            {
                "enrollment": digest(study.PIN),
                "source_screen": digest(OUT / "source-exposure.json"),
                "scope": "Historical 208-request exposure screen. The two company-year duplicates each share their issuer vote. New prompt duplication and publisher split checks are recorded with the scaled training corpus.",
                **lineage_results(fitted),
            },
        )
    else:
        save(
            FOLDER / "lineage-sensitivity.json",
            {"audit": digest(PIN), **lineage_results(ARMS)},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("audit", "score"))
    cli.add_argument(
        "--scale",
        action="store_true",
        help="Score completed scaled readers on the same retained source lineages.",
    )
    args = cli.parse_args()
    audit() if args.phase == "audit" else sensitivity(args.scale)
