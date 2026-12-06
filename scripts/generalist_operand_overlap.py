"""Audit new fit exposure and recompute ordinary effects on previously screened lineages."""

import argparse
from collections import Counter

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


def sensitivity():
    cases = read(DATA / "development.json")
    previous = read(OUT / "source-exposure.json")["splits"]["development"]
    keep, groups = retained_lineages(cases, previous)
    base = flags("base", LONG)
    arms = {}
    for arm in ARMS:
        a = flags(arm, LONG)
        # macro_interval resamples independent groups in strata of family and then
        # weights families equally. A company appearing in two years gets one vote.
        keys = [(f, g) for f, g in groups]
        values = [
            [
                sum(
                    int(a[cases[i]["id"]][m]) - int(base[cases[i]["id"]][m])
                    for i in groups[k]
                )
                / len(groups[k])
                for m in ("exact", "content")
            ]
            for k in keys
        ]
        estimates = macro_interval(values, keys)
        arms[arm] = dict(zip(("strict", "content"), estimates, strict=True))
    save(
        FOLDER / "lineage-sensitivity.json",
        {
            "audit": digest(PIN),
            "requests": len(keep),
            "lineages": len(groups),
            "vs_base": arms,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("audit", "score"))
    audit() if cli.parse_args().phase == "audit" else sensitivity()
