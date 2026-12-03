"""Charge the native workers that produced the selected first-seed release."""

import math
from collections import defaultdict
from loopqwen.io import digest, read, save
from scripts.generalist_material import OUT


def account():
    groups = {
        "supervised": [f"generalist-12031-{h}" for h in (96, 768, 3072)],
        "soft_targets": [f"soft-labels-{h}" for h in (1024, 4096)],
        "distillation": [f"distill-12031-{h}" for h in (1024, 4096)],
        "native_mining": [
            "generate-distilled-12031-4096-q8-training-errors-thinking-b8"
        ],
        "preference_reference": [
            f"preference-12031-reference-{h}" for h in (512, 2048)
        ],
        "preference_fit": [f"preference-12031-fit-{h}" for h in (512, 2048)],
    }
    ledger = defaultdict(list)
    for p in sorted((OUT / "charges").glob("*.json")):
        r = read(p)
        ledger[r["job"]].append((p, r))
    final_dispatch = min(
        r["dispatch"]
        for _, r in ledger["preference-12031-fit-2048"]
        if r["status"] == "finished"
    )
    inputs = {}
    totals = {}
    for stage, jobs in groups.items():
        seconds = 0.0
        for job in jobs:
            runs = [(p, r) for p, r in ledger[job] if r["dispatch"] <= final_dispatch]
            if not runs or not any(r["status"] == "finished" for _, r in runs):
                raise ValueError(f"Missing completed worker {job}")
            for p, r in runs:
                if r["status"] == "running":
                    raise ValueError(f"Unsettled worker {job}")
                inputs[str(p)] = digest(p)
                seconds += r["seconds"]
        totals[stage] = seconds
    upfront = sum(totals.values())
    policy = {}
    for mode in ("thinking", "thinking-long", "thinking-queued"):
        path = OUT / "comparison/development" / mode / "preference-12031-2048-q8.json"
        report = read(path)
        inputs[str(path)] = digest(path)
        cost = report["service"]
        saving = cost["base_seconds"] - cost["candidate_seconds"]
        n = sum(r["n"] for r in report["primary"]["families"].values())
        if n != 224 or report["control"] != "base":
            raise ValueError("Wrong deployment comparison")
        policy[mode] = {
            "jobs_per_workload": n,
            "seconds_saved_per_workload": saving,
            "whole_workloads_to_offset_native_preparation": math.ceil(upfront / saving)
            if saving > 0
            else None,
            "continuous_job_equivalent": n * upfront / saving if saving > 0 else None,
            "student_exact": sum(
                r["candidate"] for r in report["primary"]["families"].values()
            ),
            "base_exact": sum(
                r["base"] for r in report["primary"]["families"].values()
            ),
        }
    save(
        OUT / "release-cost/preference-12031-2048-q8.json",
        {
            "scope": "Measured charged native worker seconds for the steps producing the portable release, including initial model loading and checkpoint I/O inside those workers, local tutor distributions, first-seed reference likelihoods and the 512 proposal decodes. Excludes prior research, release selection, evaluation, data download and CPU preparation outside the listed worker charges. The serving comparison uses untouched BF16 Base and the trained eight-bit model. The time crossover assumes repetition of the same workload mix, and the two deployments have different answer quality.",
            "charges_and_comparisons": inputs,
            "native_preparation_seconds": upfront,
            "stages": totals,
            "service_policies": policy,
        },
    )
    print(
        round(upfront, 2),
        [
            (
                m,
                round(r["seconds_saved_per_workload"], 2),
                r["whole_workloads_to_offset_native_preparation"],
            )
            for m, r in policy.items()
        ],
    )


if __name__ == "__main__":
    account()
