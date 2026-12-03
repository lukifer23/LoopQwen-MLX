"""Charge the native workers that produced the selected first-seed release."""

import argparse
import math
from collections import defaultdict
from pathlib import Path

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


def average_cost(stage):
    from scripts.generalist_weight_average import names

    _, tag = names(stage)
    derived = read(OUT / "weight-average" / (tag + ".json"))
    primary = read(OUT / "release-cost/preference-12031-2048-q8.json")
    jobs = ["generalist-28019-768", "generalist-28019-3072"]
    if stage == "preference":
        jobs.extend(
            [
                "distill-28019-4096",
                "preference-28019-reference-2048",
                "preference-28019-fit-2048",
            ]
        )
    invoices = {}
    first = 0.0
    for name, expected in primary["charges_and_comparisons"].items():
        path = Path(name)
        if path.parent != OUT / "charges":
            continue
        r = read(path)
        if stage == "seed" and not r["job"].startswith("generalist-12031-"):
            continue
        if digest(path) != expected:
            raise ValueError(path)
        first += r["seconds"]
        invoices[name] = expected
    if stage == "preference" and not math.isclose(
        first, primary["native_preparation_seconds"]
    ):
        raise ValueError("First-seed invoice is incomplete")
    records = [(p, read(p)) for p in (OUT / "charges").glob("*.json")]
    second = 0.0
    for job in jobs:
        runs = [(p, r) for p, r in records if r["job"] == job]
        # Later campaign replays can verify an existing optimizer with a no-op.
        # Count attempts through initial completion of this actual training stage.
        end = min(r["dispatch"] for _, r in runs if r["status"] == "finished")
        for p, r in runs:
            if r["dispatch"] <= end:
                if r["status"] == "running":
                    raise ValueError(p)
                second += r["seconds"]
                invoices[str(p)] = digest(p)
    result = {
        "derived": derived["sha256"],
        "stage": stage,
        "first_parent_native_seconds": first,
        "second_parent_incremental_native_seconds": second,
        "unique_native_worker_seconds": first + second,
        "cpu_assembly_seconds": derived["assembly_seconds"],
        "serving_delta_bytes": derived["release_bytes"],
        "worker_invoices": invoices,
        "scope": "Price both fitted parents once, including their timed loading and checkpoint I/O. Shared teacher distributions and the original mining pass occur once in the preference parent pair. Excludes CPU corpus preparation, research and evaluation. The derived release has no optimizer.",
    }
    save(OUT / "release-cost" / (tag + ".json"), result)
    print(tag, first, second, first + second)


def revision_cost(mode):
    name = f"revision-{mode}-12031-2048"
    arm = name + "-q8"
    primary = read(OUT / "release-cost/preference-12031-2048-q8.json")
    average = read(OUT / "release-cost/average-seed-3072.json")
    parent = {
        key: sha
        for key, sha in primary["charges_and_comparisons"].items()
        if Path(key).parent == OUT / "charges"
    }
    parent.update(average["worker_invoices"])
    extra_jobs = {
        f"generate-seed-{seed}-3072-q8-seed-proposals-thinking-queued-b8"
        for seed in (12031, 28019)
    } | {name}
    inputs = dict(parent)
    prepared = {}
    for p in sorted((OUT / "charges").glob("*.json")):
        r = read(p)
        if r["job"] in extra_jobs:
            prepared.setdefault(r["job"], []).append((p, r))
    if prepared.keys() != extra_jobs:
        raise ValueError("Missing verified-corpus preparation invoices")
    for job, attempts in prepared.items():
        end = min(r["dispatch"] for _, r in attempts if r["status"] == "finished")
        for path, row in attempts:
            if row["dispatch"] <= end:
                if row["status"] == "running":
                    raise ValueError(f"Unsettled {job}")
                inputs[str(path)] = digest(path)
    by_stage = defaultdict(float)
    for path, sha in inputs.items():
        if digest(Path(path)) != sha:
            raise ValueError(path)
        r = read(path)
        stage = (
            "new_fit"
            if r["job"] == name
            else "pair_generation"
            if r["job"] in extra_jobs
            else "trained_ancestors"
        )
        by_stage[stage] += r["seconds"]
    total = sum(by_stage.values())
    service = {}
    for protocol in ("thinking", "thinking-long"):
        p = OUT / "comparison/development" / protocol / (arm + ".json")
        result = read(p)
        saving = (
            result["service"]["base_seconds"] - result["service"]["candidate_seconds"]
        )
        service[protocol] = {
            "charge_source": digest(p),
            "seconds_saved_per_224": saving,
            "workloads_to_offset_upfront": math.ceil(total / saving)
            if saving > 0
            else None,
        }
    save(
        OUT / "release-cost" / (arm + ".json"),
        {
            "invoices": inputs,
            "stages": dict(by_stage),
            "unique_native_worker_seconds": total,
            "serving": service,
            "scope": "Single release from scratch counting both native supervised ancestors, the shared preference and distillation work, both proposal generators and this final fit once. Excludes CPU material preparation, research selection and evaluation. Time crossover assumes repetition of this specific workload with distinct answer quality.",
        },
    )
    print(arm, dict(by_stage), total)


def preference_replica_cost():
    arm = "preference-28019-2048-q8"
    parent_bill = OUT / "release-cost/preference-12031-2048-q8.json"
    joint_bill = OUT / "release-cost/average-preference-2048.json"
    primary, joint = read(parent_bill), read(joint_bill)
    shared = {
        k: primary["stages"][k]
        for k in ("supervised", "soft_targets", "distillation", "native_mining")
    }
    incremental = joint["second_parent_incremental_native_seconds"]
    total = sum(shared.values()) + incremental
    inputs = {str(p): digest(p) for p in (parent_bill, joint_bill)}
    service = {}
    for mode, control in (
        ("thinking", "base"),
        ("thinking", "base-q8"),
        ("thinking-long", "base"),
    ):
        name = arm if control == "base" else arm + "-vs-" + control
        p = OUT / "comparison/development" / mode / (name + ".json")
        comparison = read(p)["service"]
        inputs[str(p)] = digest(p)
        saving = comparison["base_seconds"] - comparison["candidate_seconds"]
        service[mode + "/" + control] = {
            "workload_requests": 224,
            "service_seconds_saved": saving,
            "from_scratch_workloads": math.ceil(total / saving) if saving > 0 else None,
            "incremental_workloads": math.ceil(incremental / saving)
            if saving > 0
            else None,
        }
    save(
        OUT / "release-cost" / (arm + ".json"),
        {
            "shared_native_preparation": shared,
            "second_lineage_incremental_seconds": incremental,
            "from_scratch_native_seconds": total,
            "service": service,
            "sources": inputs,
            "scope": "The shared miner is the first distilled parent. Charge its teacher preparation, supervised and distillation fits and mined decodes once. The first preference fit and averaging are outside this replica's dependency chain. Crossovers count repetitions of the measured mix, excluding data preparation, selection and external costs. Task success differs between deployments.",
        },
    )
    print(arm, total, incremental, service)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--average", choices=("seed", "preference"))
    modes.add_argument("--revision", choices=("contrast", "preserve"))
    modes.add_argument("--preference-replica", action="store_true")
    args = p.parse_args()
    if args.preference_replica:
        preference_replica_cost()
    elif args.average:
        average_cost(args.average)
    elif args.revision:
        revision_cost(args.revision)
    else:
        account()
