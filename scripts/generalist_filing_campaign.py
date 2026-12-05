"""Score matched filing and table fits against each other, their parent and untouched Base."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from loopqwen.io import digest, read, save
from loopqwen.store import Store
from scripts.generalist_anchor_data import ACTORS as ANCHORS
from scripts.generalist_anchor_workload import workload
from scripts.generalist_calculator_results import paired
from scripts.generalist_campaign import commands
from scripts.generalist_delivery_fit import positions
from scripts.generalist_filing_fit import ARMS, DESIGN, FOLDER, MODES, PIN, TRAIN
from scripts.generalist_fit import RELEASE, STORE
from scripts.generalist_material import OUT, lines
from scripts.generalist_report_context import FOLDER as CONTEXT
from scripts.generalist_report_context import analyze
from scripts.generalist_select import evidence

PARENT = ANCHORS[0]
PROTOCOL = "thinking-calculator"


def exposure(mode):
    arm = ARMS[MODES.index(mode)]
    tag = arm.removesuffix("-1024-q8")
    rows = list(lines(TRAIN))
    costs = defaultdict(Counter)
    manifests = []
    for end in range(64, 1025, 64):
        p = FOLDER / "fit" / f"{tag}-{end}.json"
        pack = read(p)
        if (
            pack["updates"] != end
            or pack["identity"]["enrollment"] != digest(PIN)
            or pack["identity"]["mode"] != mode
        ):
            raise ValueError("Fit pack references a different source or treatment")
        for step, (a, b) in enumerate(
            zip(pack["records"], rows[end - 64 : end], strict=True), end - 63
        ):
            if (
                a["step"],
                a["sequence"],
                a["targets"],
                a["source"],
                a["family"],
                a["edition"],
                a["query"],
            ) != (
                step,
                len(b.get(mode, b["compact"])) + len(b["a"]) - 1,
                len(positions(b)),
                b["source"],
                b["family"],
                b.get("edition"),
                b.get("query"),
            ):
                raise ValueError(
                    "Optimizer saw different source, target or evidence tokens"
                )
            costs[a["family"]].update(
                updates=1,
                sequence=a["sequence"],
                targets=a["targets"],
                seconds=a["seconds"],
            )
        manifests.append(digest(p))
    charge = sorted(
        (
            r
            for p in (OUT / "charges").glob("*.json")
            if (r := read(p)).get("budget_group") == "generalist-filing-context-" + mode
        ),
        key=lambda r: r["dispatch"],
    )
    if not charge or any(r["status"] == "running" for r in charge):
        raise ValueError("Missing final fitting charges")
    save(
        FOLDER / (mode + "-exposure.json"),
        {
            "arm": arm,
            "design": digest(DESIGN),
            "enrollment": digest(PIN),
            "packs": manifests,
            "families": costs,
            "optimizer_seconds": pack["seconds"],
            "worker_seconds": sum(r["seconds"] for r in charge),
            "attempts": [
                {
                    "job": r["job"],
                    "status": r["status"],
                    "worker_seconds": r["seconds"],
                    "peak_mlx": r["final"]["peak"],
                    "stop_reason": r.get("reason"),
                }
                for r in charge
            ],
            "gate": pack["gate"],
            "peak_mlx": max(r["final"]["peak"] for r in charge if "final" in r),
        },
    )


def grade_arm(mode):
    arm = ARMS[MODES.index(mode)]
    tag = arm.removesuffix("-q8")
    run, grade = commands(
        Path("outputs/generalist-filing"), FOLDER / (mode + "-commands.json")
    )
    exposure(mode)
    run("recovery", tag)
    run("lineage_storage", tag)
    grade_service(arm, run, grade)
    run("retention", arm)
    run("retention_effects", arm, "base")
    run("audio_work_order", arm)


def grade_service(arm, run, grade):
    grade(arm)
    run("compare", arm, "development")
    run("calculator_results", "ordinary", "--arm", arm)
    for script in ("score", "content"):
        run(script, arm, "development", "--protocol", PROTOCOL)
    for control in ("base", PARENT):
        run("compare", arm, "development", "--protocol", PROTOCOL, "--control", control)
    for split, phase in (
        ("calculator-exhibits", "exhibits"),
        ("calculator-tatqa", "transfer"),
    ):
        run("evaluate", arm, split)
        run("calculator_results", phase, "--arm", arm)
    run("evaluate", arm, "report-context")
    analyze(arm)


def summary():
    status = {}
    cases = {}
    tables = {}
    sources = {}
    for arm in ("base", PARENT, *ARMS):
        cases[arm], info = workload(arm)
        path = CONTEXT / (arm + ".json")
        ctx = read(path)
        tables[arm] = ctx["complete"]
        sources[arm] = digest(path)
        status[arm] = {
            "workload": info,
            "expanded": sum(ctx["complete"].values()),
            "change_with_context": ctx["effect"],
            "context_cost": ctx["cost"],
            "context_counts": ctx["conditions"],
            "ordinary_table": ctx["table_vs_original"],
        }
    result = {}
    for arm in ARMS:
        retain = evidence(arm)
        relative = {
            domain: paired(values, cases[PARENT][domain])
            for domain, values in cases[arm].items()
        }
        result[arm] = {
            "vs_parent": relative,
            "context_vs_parent": paired(tables[arm], tables[PARENT]),
            "context_vs_base": paired(tables[arm], tables["base"]),
            "retention": retain,
            "retained": retain["prose_ok"]
            and all(e["interval"][0] > -0.03 for e in relative.values()),
        }
    filing, compact = ARMS
    primary = paired(tables[filing], tables[compact])
    save(
        FOLDER / "result.json",
        {
            "design": digest(DESIGN),
            "context_hashes": sources,
            "arms": status,
            "comparisons": result,
            "primary": primary,
            "matched_compact": {
                k: paired(cases[filing][k], cases[compact][k]) for k in cases[filing]
            },
            "primary_pass": primary["gain"] >= 0.05 and primary["interval"][0] > 0,
            "eligible_for_replication": primary["gain"] >= 0.05
            and primary["interval"][0] > 0
            and result[filing]["retained"],
        },
    )
    print(primary, flush=True)


def fit_arm(mode, run):
    if mode == "compact":
        run("filing_fit", mode)
        return
    from scripts.generalist_filing_checkpoint import LINEAGE, QUAL, identity

    db = Store(root=STORE)
    try:
        gens = db.generations(LINEAGE)
    finally:
        db.close()
    step = gens[0]["step"] if gens else 0
    if step < 192:
        run("filing_fit", "filing", "--until", 192)
    proof = read(QUAL) if QUAL.is_file() else {}
    if step <= 192 and (
        step < 192
        or proof.get("generation") != gens[0]["manifest"]
        or proof.get("identity") != identity()
    ):
        run("filing_checkpoint", "qualify")
    run("filing_checkpoint", "resume")


def campaign():
    problems = {}
    for mode, arm in zip(MODES, ARMS, strict=True):
        try:
            if not (RELEASE / (arm.removesuffix("-q8") + ".safetensors")).exists():
                run, _ = commands(
                    Path("outputs/generalist-filing"),
                    FOLDER / (mode + "-fit-commands.json"),
                )
                fit_arm(mode, run)
            grade_arm(mode)
        except (RuntimeError, ValueError, FileNotFoundError) as exc:
            problems[mode] = str(exc)
    save(FOLDER / "disposition.json", {"failures": problems, "design": digest(DESIGN)})
    if problems:
        raise RuntimeError(problems)
    summary()


def ordinary_transfer():
    run, grade = commands(
        Path("outputs/generalist-filing"), FOLDER / "long-commands.json"
    )
    for arm in ARMS:
        grade(arm, "thinking-long")
        for control in ("base", PARENT):
            run(
                "compare",
                arm,
                "development",
                "--protocol",
                "thinking-long",
                "--control",
                control,
            )
    run(
        "compare",
        ARMS[0],
        "development",
        "--protocol",
        "thinking-long",
        "--control",
        ARMS[1],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("run", "report", "allowance", *MODES))
    phase = p.parse_args().phase
    if phase == "run":
        campaign()
    elif phase == "report":
        summary()
    elif phase == "allowance":
        ordinary_transfer()
    else:
        grade_arm(phase)
