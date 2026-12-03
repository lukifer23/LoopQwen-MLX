"""Replay the generic table and arithmetic reader on the complete ordinary development workload."""

import argparse
import time
from collections import Counter, defaultdict
from contextlib import closing

import numpy as np

from loopqwen.exhibit_agreement import ordinary
from loopqwen.exhibit_retrieval import open_index
from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import ACTORS, FOLDER
from scripts.generalist_content import content
from scripts.generalist_exhibit_retrieval import INDEX
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_report_fallback import agrees
from scripts.generalist_score import grade, instruction_flags, numeric
from scripts.generalist_seed_comparison import retained_lineages
from scripts.generalist_trajectory_extension import macro_interval

DESIGN = ROOT / "exhibit-agreement-ordinary.md"
ARMS = (*ACTORS, "preference-28019-2048-q8")


def run(arm, protocol):
    panel = DATA / "development.json"
    questions = read(panel)
    if (
        digest(panel) != read(ROOT / "panels.json")["splits"]["development"]["sha256"]
        or digest(INDEX) != read(FOLDER / "retrieved-programs.json")["index_sha256"]
    ):
        raise ValueError("Source or index changed")
    source = OUT / "scores/development" / protocol / "batch-8" / (arm + ".json")
    scores = read(source)
    screens_path = OUT / "content/development" / protocol / (arm + ".json")
    screen = {r["id"]: r["screen"] for r in read(screens_path)["rows"]}
    batches = sorted(
        (OUT / "generation/development" / protocol / "batch-8" / arm).glob("*.json")
    )
    raw = [r for p in batches for r in read(p)["rows"]]
    inputs = {
        str(p): digest(p)
        for p in (
            panel,
            INDEX,
            source,
            screens_path,
            DESIGN,
            OUT / "source-exposure.json",
            ROOT / "finance-interventions.json",
            *batches,
        )
    }
    finance = {
        r["id"]: r
        for r in read(ROOT / "finance-interventions.json")["sources"]
        if "calculated" in r
    }
    totals = Counter()
    families = defaultdict(Counter)
    requests = {}
    differences = []
    routes = Counter()
    start = time.perf_counter()
    with closing(open_index(INDEX)) as db:
        actions = [
            ordinary(db, q["prompt"], r) for q, r in zip(questions, raw, strict=True)
        ]
    extra = time.perf_counter() - start
    flags = iter(
        instruction_flags(
            [
                {"gold": q["gold"], "answer": action[0]}
                for q, r, action in zip(questions, raw, actions, strict=True)
                if q["grader"] == "ifeval" and action[1] != "ordinary"
            ]
        )
        if any(
            q["grader"] == "ifeval" and a[1] != "ordinary"
            for q, a in zip(questions, actions, strict=True)
        )
        else []
    )
    for q, r, original, action in zip(
        questions, raw, scores["rows"], actions, strict=True
    ):
        key = q["id"]
        if key != r["id"] or key != original["id"]:
            raise ValueError("Mismatched native request")
        val, method, proof = action
        routes[method] += 1
        before = bool(original["primary"])
        old_screen = bool(screen.get(key, original.get("strict_checker", False)))
        hit, new_screen = before, old_screen
        if method != "ordinary":
            if q["grader"] == "ifeval":
                hit = new_screen = next(flags)
            else:
                hit, new_screen = grade(q, val), content(q, val)
            requests[key] = {
                "method": method,
                "original": r["visible"],
                "answer": val,
                "proof": proof,
            }
        c = Counter(
            n=1,
            original_exact=before,
            exact=hit,
            original_screen=old_screen,
            screen=new_screen,
            rescues=hit and not before,
            spoils=before and not hit,
            screen_rescues=new_screen and not old_screen,
            screen_spoils=old_screen and not new_screen,
        )
        if key in finance:
            v = finance[key]
            target = numeric(str(v["human_target"]))
            tol = float(v["tolerance"])
            c.update(
                finance_n=1,
                original_publisher=agrees(r["visible"], target, tol),
                publisher=agrees(val, target, tol),
            )
        totals.update(c)
        families[q["family"]].update(c)
        differences.append([int(hit) - before, int(new_screen) - old_screen])
    _, groups = retained_lineages(
        questions, read(OUT / "source-exposure.json")["splits"]["development"]
    )
    result = {
        "inputs": inputs,
        "routes": routes,
        "totals": totals,
        "families": families,
        "substitutions": requests,
        "source_disjoint_effects": macro_interval(np.array(differences), groups),
        "source_groups": len(groups),
        "native_service_seconds": scores["seconds"],
        "additional_seconds": extra,
        "total_seconds": extra + scores["seconds"],
        "scope": "Original 224 real completions. Public prompt and reply only for the deployed rule. Uses the existing registered exact and content scoring, with an extra publisher precision diagnostic on the qualified finance subset.",
    }
    save(FOLDER / "agreement/ordinary" / protocol / (arm + ".json"), result)
    print(
        arm,
        protocol,
        totals["original_exact"],
        totals["exact"],
        totals["original_screen"],
        totals["screen"],
        totals["rescues"],
        totals["spoils"],
        routes,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("protocol", choices=("thinking", "thinking-long"))
    run(**vars(p.parse_args()))
