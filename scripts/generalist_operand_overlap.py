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


def scaled_exposure():
    from scripts.generalist_material import EXT
    from scripts.generalist_service_scale_data import PIN as data_pin
    from scripts.generalist_service_scale_data import TRAIN as train_path
    from scripts.generalist_service_scale_fit import FOLDER as folder

    previous = OUT / "source-exposure.json"
    spans = folder / "overlap.json"
    old = read(previous)
    matches = read(spans)["corpora"]["service-scale"]
    if (
        matches["sha256"] != digest(train_path)
        or matches["sha256"] != read(data_pin)["training"]
    ):
        raise ValueError("Different fitting exposure")
    books = {}
    for split in ("train", "dev"):
        path = EXT / "coqa" / ("coqa-" + split + "-v1.0.json")
        if digest(path) != old["inputs"][str(path)]:
            raise ValueError(path)
        for r in read(path)["data"]:
            filename = r["filename"]
            if r["source"] == "gutenberg":
                filename = filename.split(".txt/", 1)[0]
            books[r["id"]] = (r["source"], filename)
    training = read(train_path)
    stories = {books[r["source"]] for r in training if r["family"] == "story"}
    filings = {
        "/".join(r["source"].split("/")[:2])
        for r in training
        if r["family"] == "edited-report"
    }
    affected = {(x["split"], x["held_id"]) for x in matches["matches"]}
    results = {}
    for split, old_set in old["splits"].items():
        p = DATA / (split + ".json")
        if digest(p) != old["inputs"][str(p)]:
            raise ValueError(p)
        cases = read(p)
        keep = set(old_set["retained_ids"])
        excluded = list(old_set["excluded"])
        new = []
        for r in cases:
            k = r["id"]
            if k not in keep:
                continue
            reasons = []
            if (split, k) in affected:
                reasons.append("Shared 32-token window with the scaled fitting corpus")
            if r["family"] == "story-comprehension" and books[r["key"]] in stories:
                reasons.append(
                    "CoQA source and filename or Gutenberg book reused in the scaled fit"
                )
            if r["family"] == "financial-reports" and r["group"] in filings:
                reasons.append("Issuer and fiscal year reused in the scaled fit")
            if reasons:
                keep.remove(k)
                new.append({"id": k, "reasons": reasons})
        result = {
            "retained_ids": [r["id"] for r in cases if r["id"] in keep],
            "excluded": excluded + new,
            "additional_exclusions": new,
            "original_kept": len(old_set["retained_ids"]),
        }
        _, groups = retained_lineages(cases, result)
        result["retained_lineages_by_family"] = Counter(f for f, _ in groups)
        results[split] = result
    save(
        folder / "source-exposure.json",
        {
            "ancestor_screen": digest(previous),
            "scaled_exact_span_screen": digest(spans),
            "scaled_train": digest(train_path),
            "splits": results,
            "scope": "Add exact 32-token matches, the 512 new story source filenames (Gutenberg grouped by book), and the 128 exhibit issuer-years to the published historical exclusions. Preserve the original full panels. The sensitivity additionally gives an issuer one vote within a family. This does not exclude all paraphrase, ancestor-corpus or upstream pretraining exposure.",
        },
    )
    return results


def planning_precision(differences, groups, future_n):
    import math
    from statistics import NormalDist

    normal = NormalDist()
    by_family = {family: [] for family in future_n}
    for (family, _), indices in groups.items():
        by_family[family].append(float(differences[indices].mean()))
    variances = {k: float(np.var(v, ddof=1)) for k, v in by_family.items()}
    strata = len(variances)
    se = math.sqrt(sum(v / future_n[k] for k, v in variances.items())) / strata
    z = normal.inv_cdf(0.975)
    offset = 0.05
    required = math.ceil(
        (z + normal.inv_cdf(0.80)) ** 2
        * sum(variances.values())
        / (strata * offset) ** 2
    )
    return {
        "paired_development_variance_by_family": variances,
        "available_independent_confirmation_groups": future_n,
        "projected_95_percent_half_width": z * se,
        "power_positive_lower_bound_at_true_five_points": normal.cdf(offset / se - z)
        if se
        else 1.0,
        "equal_groups_per_family_for_80_percent_power": required,
        "balanced_total_independent_groups": strata * required,
    }


def lineage_results(readers, audit=None, future_n=None):
    cases = read(DATA / "development.json")
    previous = (
        audit
        if audit is not None
        else read(OUT / "source-exposure.json")["splits"]["development"]
    )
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
        if future_n is not None:
            arms[arm]["content_precision_forecast"] = planning_precision(
                values[:, 1], groups, future_n
            )
    return {"requests": len(keep), "lineages": len(groups), "vs_base": arms}


def sensitivity(scale=False):
    if scale:
        from scripts import generalist_service_scale_fit as study

        fitted = [a for a in study.ARMS if (study.FOLDER / (a + ".json")).exists()]
        if not fitted:
            raise ValueError("No graded scaled reader")
        screened = scaled_exposure()
        save(
            study.FOLDER / "lineage-sensitivity.json",
            {
                "enrollment": digest(study.PIN),
                "source_screen": digest(OUT / "source-exposure.json"),
                "scope": "Historical 208-request exposure screen. The two company-year duplicates each share their issuer vote. New prompt duplication and publisher split checks are recorded with the scaled training corpus.",
                **lineage_results(fitted),
                "precision_scope": "Normal approximation using observed development variance of paired source-level content differences, equal family weights, independent within-family source lineages and the reserved counts, without opening confirmation answers. Power concerns a positive lower bound at a true five-point effect. It omits the simultaneous point-estimate, family-floor, latency, retention and replication requirements.",
                "plus_scaled_exposure": lineage_results(
                    fitted,
                    screened["development"],
                    screened["confirmation"]["retained_lineages_by_family"],
                ),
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
