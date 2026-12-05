"""Evaluate the three new native releases and compare each matched rehearsal pair."""

import argparse
from collections import Counter
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_anchor_workload import workload
from scripts.generalist_calculator_results import paired
from scripts.generalist_campaign import commands
from scripts.generalist_delivery_fit import positions
from scripts.generalist_filing_campaign import CONTEXT, grade_service
from scripts.generalist_material import OUT
from scripts.generalist_prose_repair import ARM as BOOK
from scripts.generalist_prose_repair import SOURCE
from scripts.generalist_select import evidence
from scripts.generalist_technical_rehearsal import ARMS, FOLDER, PIN, path

PARENT = SOURCE.stem + "-q8"
PAIRS = [(BOOK, ARMS["mixed-48109"]), (ARMS["book-59117"], ARMS["mixed-59117"])]


def exposure(mode):
    arm = ARMS[mode]
    tag = arm.removesuffix("-512-q8")
    pin = read(PIN)
    schedule = path(mode)
    if digest(schedule) != pin["schedules"][mode]["training"]:
        raise ValueError(schedule)
    rows = read(schedule)
    counts = Counter()
    packs = {}
    for start in range(0, 512, 64):
        p = FOLDER / "fit" / f"{tag}-{start + 64}.json"
        pack = read(p)
        if pack["identity"]["enrollment"] != digest(PIN):
            raise ValueError("Optimizer enrollment disagrees")
        for i, (r, s) in enumerate(
            zip(rows[start : start + 64], pack["records"], strict=True), start + 1
        ):
            if (
                i,
                r["family"],
                r["source"],
                len(positions(r)),
                len(r["compact"]) + len(r["a"]) - 1,
            ) != (s["step"], s["family"], s["source"], s["targets"], s["shifted"]):
                raise ValueError("Optimizer exposure disagrees")
            counts.update(targets=s["targets"], updates=1, shifted=s["shifted"])
        packs[str(p)] = digest(p)
    worker = [
        r
        for p in (FOLDER / "charges").glob("*.json")
        if (r := read(p))["job"].startswith(tag + "-") and r["stage"] == "fit"
    ]
    if not worker or any(r["status"] == "running" for r in worker):
        raise ValueError("Incomplete fitting cost")
    return {
        "training": digest(schedule),
        "packs": packs,
        "exposure": counts,
        "optimizer_seconds": pack["seconds"],
        "worker_seconds": sum(r["seconds"] for r in worker),
        "peak_mlx_bytes": max(r["final"]["peak"] for r in worker if r.get("final")),
    }


def evaluate(mode):
    arm = ARMS[mode]
    info = exposure(mode)
    save(FOLDER / (mode + "-exposure.json"), info)
    log = Path("outputs/generalist-technical") / mode
    run, grade = commands(log, FOLDER / (mode + "-commands.json"))
    tag = arm.removesuffix("-q8")
    run("recovery", tag)
    run("lineage_storage", tag)
    run("retention", arm)
    run("retention_effects", arm, "base")
    grade_service(arm, run, grade)


def report():
    summaries = {}
    jobs = {}
    for arm in ("base", PARENT, BOOK, *ARMS.values()):
        jobs[arm], summary = workload(arm)
        expanded = read(CONTEXT / (arm + ".json"))["complete"]
        jobs[arm]["expanded"] = expanded
        ordinary = read(
            OUT / "scores/development/thinking-calculator/batch-8" / (arm + ".json")
        )
        domains = Counter()
        for row in ordinary["rows"]:
            domains[row["family"]] += int(row["primary"])
        summaries[arm] = {
            "workload": summary,
            "ordinary_domains": domains,
            "expanded": sum(expanded.values()),
        }
        if arm != "base":
            summaries[arm]["retention"] = evidence(arm)

    def comparison(lhs, rhs):
        return {k: paired(v, jobs[rhs][k]) for k, v in jobs[lhs].items()}

    decisions = {}
    for book, mixed in PAIRS:
        from scripts.generalist_retention_effects import effects

        effects(mixed, book)
        ret = read(OUT / "retention-effects" / (mixed + "-vs-" + book + ".json"))[
            "measurements"
        ]
        doc = ret["documentation"]
        vs_parent = comparison(mixed, PARENT)
        gates = {
            "documentation_improves": doc["nll_penalty"] <= -0.02
            and doc["interval"][1] < 0,
            "retention_vs_base": summaries[mixed]["retention"]["prose_ok"],
            "action_vs_parent": all(
                v["interval"][0] > -0.03 for v in vs_parent.values()
            ),
        }
        decisions[mixed] = {
            "book": book,
            "retention_change": ret,
            "actions_vs_book": comparison(mixed, book),
            "actions_vs_parent": vs_parent,
            "actions_vs_base": comparison(mixed, "base"),
            "gates": gates,
        }
    save(
        FOLDER / "result.json",
        {
            "enrollment": digest(PIN),
            "arms": summaries,
            "comparisons": decisions,
            "passes_both_seeds": all(
                all(r["gates"].values()) for r in decisions.values()
            ),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=(*ARMS, "report"))
    phase = parser.parse_args().phase
    if phase == "report":
        report()
    else:
        evaluate(phase)
