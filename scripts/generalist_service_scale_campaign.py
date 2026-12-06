"""Fit, restore, and evaluate each large-corpus native reader before starting its sibling."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import FOLDER as EXHIBITS
from scripts.generalist_calculator_results import paired
from scripts.generalist_campaign import commands
from scripts.generalist_decision_results import effect
from scripts.generalist_delivery_fit import positions
from scripts.generalist_fit import RELEASE
from scripts.generalist_operand_campaign import LONG, delivered
from scripts.generalist_operand_results import NUMERIC, flags, native, paired_sources
from scripts.generalist_service_scale_fit import (
    ARMS,
    FOLDER,
    MODES,
    OUT,
    PARENT,
    PIN,
    SEEDS,
    schedule,
)


def grade_arm(arm, run, grade):
    if not (OUT / "content/development" / LONG / (PARENT + ".json")).exists():
        delivered(PARENT, run)
    if not (OUT / "retention-effects" / (arm + "-vs-base.json")).exists():
        run("retention", arm)
        run("retention_effects", arm, "base")
    if not (OUT / "content/development" / LONG / (arm + ".json")).exists():
        grade(arm, "thinking-long")
        delivered(arm, run)
    for ctrl in ("base", PARENT):
        suffix = "" if ctrl == "base" else "-vs-" + ctrl
        if not (
            OUT / "comparison/development" / LONG / (arm + suffix + ".json")
        ).exists():
            run("compare", arm, "development", "--protocol", LONG, "--control", ctrl)
    for split, phase, folder in (
        ("calculator-exhibits", "exhibits", "exhibits"),
        ("calculator-tatqa", "transfer", "calculator-tatqa"),
    ):
        if not (EXHIBITS / folder / (arm + ".json")).exists():
            run("evaluate", arm, split)
            run("calculator_results", phase, "--arm", arm)


def fitted(arm, *, folder=FOLDER, pin=PIN, training_rows=None):
    _, mode, seed, _, _ = arm.split("-")
    tag = arm.removesuffix("-q8")
    rr = schedule(mode, int(seed)) if training_rows is None else training_rows
    family = defaultdict(Counter)
    durations = []
    enrolled = digest(pin)
    for end in range(64, 6145, 64):
        p = folder / "fit" / (tag.removesuffix("-6144") + f"-{end}.json")
        batch = read(p)
        if batch["identity"]["enrollment"] != enrolled or batch["updates"] != end:
            raise ValueError(p)
        for i, (r, step) in enumerate(
            zip(rr[end - 64 : end], batch["records"], strict=True), end - 63
        ):
            if (
                i,
                r["source"],
                r["family"],
                len(r["compact"]) + len(r["a"]) - 1,
                len(positions(r)),
            ) != (
                step["step"],
                step["source"],
                step["family"],
                step["shifted"],
                step["targets"],
            ):
                raise ValueError(p)
            family[r["family"]].update(
                updates=1, shifted=step["shifted"], targets=step["targets"]
            )
            durations.append(step["seconds"])
    expo = sum(family.values(), Counter())
    charges = [
        r
        for p in (folder / "charges").glob("*.json")
        if (r := read(p))["job"] in {tag, tag.removesuffix("-6144") + "-64"}
    ]
    if not charges or any(r["status"] == "running" for r in charges):
        raise ValueError("Unsettled optimizer worker")
    restore = read(OUT / "verified-resume" / (tag + ".json"))
    if [g["optimizer_step"] for g in restore["generations"]] != [6144, 6080]:
        raise ValueError("Missing live optimizer horizon")
    return {
        "weights": restore["release"],
        "sums": expo,
        "families": family,
        "optimizer_seconds": batch["seconds"],
        "worker_seconds": sum(r["seconds"] for r in charges),
        "step_seconds_median_p95": np.quantile(durations, [0.5, 0.95]).tolist(),
        "targets_per_optimizer_second": expo["targets"] / batch["seconds"],
        "peak_mlx_bytes": max(r["final"]["peak"] for r in charges),
        "storage": read(OUT / "storage" / (tag + ".json"))["totals"],
        "verified_resume": digest(OUT / "verified-resume" / (tag + ".json")),
    }


def arm_receipt(arm, *, folder=FOLDER, pin=PIN):
    result = folder / (arm + ".json")
    stats = {}
    for a in (arm, "base", PARENT):
        all_scores = read(OUT / "scores/development" / LONG / "batch-8" / (a + ".json"))
        retention = read(OUT / "retention" / (a + ".json"))
        stats[a] = {
            "seconds": all_scores["seconds"],
            "capped": sum(v["capped"] for v in all_scores["rows"]),
            "retention": retention["summary"],
            "publishers": {
                k: read(EXHIBITS / k / (a + ".json"))["complete"]
                for k in ("exhibits", "calculator-tatqa")
            },
        }
    a = flags(arm, LONG)
    base = flags("base", LONG)
    broad = paired_sources([(a, base)], "content")
    fin = effect([(stats[arm]["publishers"], stats[PARENT]["publishers"])])
    retain = read(OUT / "retention-effects" / (arm + "-vs-base.json"))
    fit = read(folder / (arm + "-fit.json"))
    if read(OUT / "retention" / (arm + ".json"))["weights"] != fit["weights"]:
        raise ValueError("Evaluation and restored fit differ")
    measured = native(arm, allow_partial=True)
    primary_workloads = (
        "development/thinking-long",
        "calculator-exhibits/thinking",
        "calculator-tatqa/thinking",
    )
    if any(
        measured[k]["requests"] != measured[k]["planned"] for k in primary_workloads
    ):
        raise ValueError("Incomplete service workload")
    gates = {
        "material_content": broad["material"],
        "family_floor": all(v["gain"] >= 0 for v in broad["families"].values()),
        "latency": stats[arm]["seconds"] <= 0.75 * stats["base"]["seconds"],
        "prose": all(v["nll_penalty"] <= 0.10 for v in retain["measurements"].values()),
        "financial_preservation": bool(fin["gain"] >= -0.03),
    }
    save(
        result,
        {
            "enrollment": digest(pin),
            "arm": arm,
            **fit,
            "native": {k: measured[k] for k in primary_workloads},
            "gates": gates,
            "content": broad,
            "strict": paired_sources([(a, base)], "exact"),
            "completed_content": paired_sources([(a, base)], "finished_content"),
            "numeric": paired_sources([(a, base)], "exact", NUMERIC),
            "publisher_vs_parent": fin,
            "publisher_pairs": {
                c: {
                    k: paired(v, stats[c]["publishers"][k])
                    for k, v in stats[arm]["publishers"].items()
                }
                for c in ("base", PARENT)
            },
            "retention": retain,
            "service": stats,
        },
    )
    print(arm, broad["candidate"], broad["control"], gates, flush=True)


def matched():
    complete = [a for a in ARMS if (FOLDER / (a + ".json")).exists()]
    result = {"complete": complete, "registered": ARMS, "matched": {}}
    for s in SEEDS:
        c, h = [f"scale-{m}-{s}-6144-q8" for m in MODES]
        if not {c, h}.issubset(complete):
            continue
        cs, hs = flags(c, LONG), flags(h, LONG)
        subset = ("story-comprehension", "instruction-following")
        preclose = {}
        for arm in (c, h):
            root = OUT / "generation/development/thinking-long/batch-8" / arm
            preclose[arm] = sum(
                r["capped"] and 248069 not in r["ids"]
                for p in root.glob("*.json")
                for r in read(p)["rows"]
                if r["family"] in subset
            )
        screen = paired_sources([(cs, hs)], "content", subset)
        result["matched"][str(s)] = {
            "content": screen,
            "capped_before_close": preclose,
            "mechanism_gate": screen["material"] and preclose[c] < preclose[h],
            "all_ordinary": paired_sources([(cs, hs)], "content"),
            "numerical": paired_sources([(cs, hs)], "exact", NUMERIC),
        }
    if set(complete) == set(ARMS):
        base = flags("base", LONG)
        pairs = [
            (
                flags(f"scale-compact-{s}-6144-q8", LONG),
                flags(f"scale-full-{s}-6144-q8", LONG),
            )
            for s in SEEDS
        ]
        result["pooled_at_fixed_orders"] = {
            "story_and_instructions": paired_sources(
                pairs, "content", ("story-comprehension", "instruction-following")
            ),
            "all_ordinary": paired_sources(pairs, "content"),
            "numerical": paired_sources(pairs, "exact", NUMERIC),
            "content_vs_base": {
                m: paired_sources([(p[i], base) for p in pairs], "content")
                for i, m in enumerate(MODES)
            },
        }
        result["whole_model_pass"] = {
            m: all(
                all(read(FOLDER / (f"scale-{m}-{s}-6144-q8.json"))["gates"].values())
                for s in SEEDS
            )
            for m in MODES
        }
    save(FOLDER / "result.json", result)


def run_one(arm):
    result = FOLDER / (arm + ".json")
    if result.exists():
        if read(result)["enrollment"] != digest(PIN):
            raise ValueError(result)
        return
    _, mode, seed, _, _ = arm.split("-")
    log = Path("outputs/generalist-service-scale") / arm
    run, grade = commands(log, FOLDER / (arm + "-commands.json"), wait_for_idle=True)
    tag = arm.removesuffix("-q8")
    if not (RELEASE / (tag + ".safetensors")).exists():
        if not (FOLDER / "fit" / (tag.removesuffix("-6144") + "-64.json")).exists():
            run("service_scale_fit", mode, "--seed", seed, "--until", 64)
        run("service_scale_fit", mode, "--seed", seed)
    run("recovery", tag)
    run("lineage_storage", tag)
    save(FOLDER / (arm + "-fit.json"), fitted(arm))
    grade_arm(arm, run, grade)
    arm_receipt(arm)
    matched()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=(*ARMS, "results"))
    name = cli.parse_args().arm
    matched() if name == "results" else run_one(name)
