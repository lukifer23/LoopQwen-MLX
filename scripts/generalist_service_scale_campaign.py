"""Fit, restore, and evaluate each large-corpus native reader before starting its sibling."""

import argparse
from collections import Counter
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import FOLDER as EXHIBITS
from scripts.generalist_calculator_results import paired
from scripts.generalist_campaign import commands
from scripts.generalist_decision_results import effect
from scripts.generalist_fit import RELEASE
from scripts.generalist_operand_campaign import LONG, delivered
from scripts.generalist_operand_results import NUMERIC, flags, paired_sources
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
            run("compare", arm, "development", "--protocol", LONG, "--control", ctrl)
    for split, phase, folder in (
        ("calculator-exhibits", "exhibits", "exhibits"),
        ("calculator-tatqa", "transfer", "calculator-tatqa"),
    ):
        if not (EXHIBITS / folder / (arm + ".json")).exists():
            run("evaluate", arm, split)
            run("calculator_results", phase, "--arm", arm)


def arm_receipt(arm):
    result = FOLDER / (arm + ".json")
    _, mode, seed, _, _ = arm.split("-")
    stats = {}
    tag = arm.removesuffix("-q8")
    rr = schedule(mode, int(seed))
    expo = Counter()
    for end in range(64, 6145, 64):
        p = FOLDER / "fit" / (tag.removesuffix("-6144") + f"-{end}.json")
        batch = read(p)
        for r, step in zip(rr[end - 64 : end], batch["records"], strict=True):
            if (r["source"], r["family"], len(r["compact"]) + len(r["a"]) - 1) != (
                step["source"],
                step["family"],
                step["shifted"],
            ):
                raise ValueError(p)
            expo.update(updates=1, shifted=step["shifted"], targets=step["targets"])
    restore = read(OUT / "verified-resume" / (tag + ".json"))
    if [g["optimizer_step"] for g in restore["generations"]] != [6144, 6080]:
        raise ValueError("Missing live optimizer horizon")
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
    gates = {
        "material_content": broad["material"],
        "family_floor": all(v["gain"] >= 0 for v in broad["families"].values()),
        "latency": stats[arm]["seconds"] <= 0.75 * stats["base"]["seconds"],
        "prose": all(v["nll_penalty"] <= 0.10 for v in retain["measurements"].values()),
        "financial_preservation": fin["gain"] >= -0.03,
    }
    save(
        result,
        {
            "enrollment": digest(PIN),
            "arm": arm,
            "weights": restore["release"],
            "optimizer_seconds": batch["seconds"],
            "sums": expo,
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
            "verified_resume": digest(OUT / "verified-resume" / (tag + ".json")),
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
    run, grade = commands(log, FOLDER / (arm + "-commands.json"))
    tag = arm.removesuffix("-q8")
    if not (RELEASE / (tag + ".safetensors")).exists():
        if not (FOLDER / "fit" / (tag.removesuffix("-6144") + "-64.json")).exists():
            run("service_scale_fit", mode, "--seed", seed, "--until", 64)
        run("service_scale_fit", mode, "--seed", seed)
    run("recovery", tag)
    run("lineage_storage", tag)
    grade_arm(arm, run, grade)
    arm_receipt(arm)
    matched()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=(*ARMS, "results"))
    name = cli.parse_args().arm
    matched() if name == "results" else run_one(name)
