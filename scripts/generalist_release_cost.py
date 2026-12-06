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


def price_service(a, b, upfront, saving, content_change):
    """Decompose measured decode time and price repeated 340-job workloads."""
    if a["prompt_tokens"] != b["prompt_tokens"]:
        raise ValueError("Different input exposure")
    sa, sb = [x["decode_time"] / x["generation_steps"] for x in (a, b)]
    volume = (b["generation_steps"] - a["generation_steps"]) * (sa + sb) / 2
    rate = (sb - sa) * (a["generation_steps"] + b["generation_steps"]) / 2
    if abs(rate + volume - (b["decode_time"] - a["decode_time"])) > 1e-6:
        raise ValueError("Decode time decomposition failed")
    return {
        "native_preparation_seconds": upfront,
        "portfolio_seconds_saved": saving,
        "portfolio_content_change": content_change,
        "portfolio_workloads_to_offset_preparation": math.ceil(upfront / saving)
        if saving > 0
        else None,
        "ordinary_prefill_seconds_saved": b["prompt_time"] - a["prompt_time"],
        "ordinary_decode_seconds_saved": b["decode_time"] - a["decode_time"],
        "ordinary_iteration_count_contribution": volume,
        "ordinary_seconds_per_iteration_contribution": rate,
    }


def scale_cost():
    from scripts.generalist_fit import RELEASE
    from scripts.generalist_service_scale_fit import ARMS, FOLDER, PARENT, PIN

    pref = "preference-12031-2048"
    prog = "calculator-program-12031-2048"
    parent = PARENT.removesuffix("-q8")
    releases = {k: read(RELEASE / (k + ".json")) for k in (pref, prog, parent)}
    if (
        releases[prog]["identity"]["parent"] != releases[pref]["sha256"]
        or releases[parent]["identity"]["parent"] != releases[prog]["sha256"]
        or releases[parent]["identity"]["teacher"] != releases[pref]["sha256"]
        or read(PIN)["parent"] != releases[parent]["sha256"]
    ):
        raise ValueError("Changed trained parent chain")
    previous = OUT / "release-cost" / (pref + "-q8.json")
    primary = read(previous)
    invoices = {
        k: v
        for k, v in primary["charges_and_comparisons"].items()
        if Path(k).parent == OUT / "charges"
    }
    stages = dict(primary["stages"])
    if abs(sum(read(k)["seconds"] for k in invoices) - sum(stages.values())) > 1e-4:
        raise ValueError("Preference learner bill differs")
    for label, job in (
        ("calculator_program", prog),
        (
            "student_proposals",
            "generate-preference-12031-2048-q8-strong-content-training-native-direct-b8",
        ),
        (
            "strong_teacher_proposals",
            "generate-strong-q4-strong-content-training-native-direct-b8",
        ),
        ("anchor_teacher_distributions", "ordinary-anchor/soft"),
        ("ordinary_anchor", parent),
    ):
        runs = [
            (p, r)
            for p in sorted((OUT / "charges").glob("*.json"))
            if (r := read(p))["job"] == job
        ]
        finish = min(r["dispatch"] for _, r in runs if r["status"] == "finished")
        used = [(p, r) for p, r in runs if r["dispatch"] <= finish]
        if any(r["status"] == "running" for _, r in used):
            raise ValueError(job)
        stages[label] = sum(r["seconds"] for _, r in used)
        invoices.update({str(p): digest(p) for p, _ in used})
    if any(digest(Path(k)) != sha for k, sha in invoices.items()):
        raise ValueError("Changed ancestor invoices")
    portfolio = FOLDER / "long-portfolio/result.json"
    service = read(portfolio)["rows"]
    common = sum(stages.values())
    records = {}
    phases = {}
    phases_invoices = {}
    for arm in ("base", PARENT, *(a for a in ARMS if a in service)):
        raw = sorted(
            (OUT / "generation/development/thinking-long/batch-8" / arm).glob("*.json")
        )
        batches = [read(p) for p in raw]
        if len(raw) != 28 or sum(len(b["rows"]) for b in batches) != 224:
            raise ValueError(arm)
        phases_invoices.update({str(p): digest(p) for p in raw})
        keys = (
            "prompt_tokens",
            "prompt_time",
            "generation_tokens",
            "generation_steps",
            "decode_time",
        )
        phases[arm] = {k: sum(b["performance"][k] for b in batches) for k in keys}
        phases[arm].update(
            stored_output_tokens=sum(len(r["ids"]) for b in batches for r in b["rows"]),
            batch_seconds=sum(b["batch_seconds"] for b in batches),
        )
    for arm in ARMS:
        if arm not in service:
            continue
        f = read(FOLDER / (arm + "-fit.json"))
        tag = arm.removesuffix("-q8")
        side = read(RELEASE / (tag + ".json"))
        if (
            side["identity"]["enrollment"] != digest(PIN)
            or f["weights"] != side["sha256"]
        ):
            raise ValueError(arm)
        increment = f["worker_seconds"]
        records[arm] = {}
        for ref in ("base", PARENT):
            upfront = increment + (common if ref == "base" else 0)
            saving = service[ref]["seconds"] - service[arm]["seconds"]
            records[arm][ref] = price_service(
                phases[arm], phases[ref], upfront, saving,
                service[arm]["content"] - service[ref]["content"],
            )
    save(
        FOLDER / "lifetime-cost.json",
        {
            "parent_native_seconds": common,
            "stages": stages,
            "ancestor_invoices": invoices,
            "portfolio_sha256": digest(portfolio),
            "phases": phases,
            "ordinary_batch_hashes": phases_invoices,
            "comparisons": records,
            "scope": "Charged local native dependencies of a single served release. Shared predecessors are paid once. Includes recorded learner, tutor and mining failures and the soft cache consumed by the hard-only anchor. Excludes public pretraining, CPU dataset preparation, research selection and evaluation. The time crossover repeats the same 340-job service mix and asserts no quality equivalence. Ordinary decode attribution is an algebraic symmetric decomposition; the per-iteration term includes precision, batch occupancy, lengths and machine variation.",
        },
    )
    print(
        round(common, 2),
        {
            a: {k: v["portfolio_workloads_to_offset_preparation"] for k, v in d.items()}
            for a, d in records.items()
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--average", choices=("seed", "preference"))
    modes.add_argument("--revision", choices=("contrast", "preserve"))
    modes.add_argument("--preference-replica", action="store_true")
    modes.add_argument("--scale", action="store_true")
    args = p.parse_args()
    if args.scale:
        scale_cost()
    elif args.preference_replica:
        preference_replica_cost()
    elif args.average:
        average_cost(args.average)
    elif args.revision:
        revision_cost(args.revision)
    else:
        account()
