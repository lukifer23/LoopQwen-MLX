"""Price every shared reader with archived long ordinary and both publisher workloads."""

import argparse
import subprocess
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import FOLDER as EXHIBITS
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_operand_campaign import LONG
from scripts.generalist_portfolio_frontier import frontier
from scripts.generalist_rehearsal_rebuild import scoring_tree
from scripts.generalist_service_scale_fit import ARMS, FOLDER

DEST = FOLDER / "long-portfolio"
PIN = ROOT / "long-service-portfolio.json"
RAW = OUT / "generation/development/thinking-long/batch-8"
PUBLISHERS = ("exhibits", "calculator-tatqa")


def enroll():
    ordinary = {
        p.name
        for p in RAW.iterdir()
        if p.is_dir() and len(list(p.glob("*.json"))) == 28
    }
    publisher = [{p.stem for p in (EXHIBITS / k).glob("*.json")} for k in PUBLISHERS]
    catalog = sorted(ordinary.intersection(*publisher))
    if set(catalog) & set(ARMS):
        raise ValueError("Enroll historical comparators before evaluating new readers")
    sources = {}
    for arm in catalog:
        for p in [
            *sorted((RAW / arm).glob("*.json")),
            *(EXHIBITS / k / (arm + ".json") for k in PUBLISHERS),
        ]:
            sources[str(p)] = digest(p)
    save(
        PIN,
        {
            "history": catalog,
            "future": ARMS,
            "hashes": sources,
            "cohort": digest(DATA / "development.json"),
            "ordinary_only": sorted(ordinary - set(catalog)),
            "incomplete_ordinary_or_publisher": sorted(
                set.union(*publisher) - set(catalog)
            ),
            "scope": "Open descriptive service portfolio. All available historical readers with the common long thinking protocol on 224 ordinary prompts and complete 64-company FinQA and 52-table TAT-QA jobs. One checkpoint per row across all three workloads. Add every completed scaled reader. One job per ordinary response or complete four-fork publisher source. Report content and completed-content frontiers separately, alongside strict and per-family counts. CPU interpretation measured during scoring. Excludes model load, training, external judging and data loading.",
        },
    )


def measure():
    pin = read(PIN)
    for path, sha in pin["hashes"].items():
        if digest(Path(path)) != sha:
            raise ValueError(path)
    if digest(DATA / "development.json") != pin["cohort"]:
        raise ValueError("Changed ordinary cohort")
    arms = [*pin["history"], *(a for a in ARMS if (FOLDER / (a + ".json")).exists())]
    missing = [a for a in arms if not (DEST / (a + ".json")).exists()]
    if missing:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
        files = [
            Path("scripts"),
            Path("loopqwen"),
            Path("experiments"),
            Path("research/experiments"),
            ROOT,
            *(RAW / a for a in missing),
        ]
        with scoring_tree(commit, files, [DATA / "development.json"], ifeval=True) as (
            tree,
            run,
        ):
            for arm in missing:
                run("calculator_results", "ordinary-long", "--arm", arm)
                run("score", arm, "development", "--protocol", LONG)
                run("content", arm, "development", "--protocol", LONG)
                s = read(
                    tree
                    / OUT
                    / "scores/development"
                    / LONG
                    / "batch-8"
                    / (arm + ".json")
                )
                c = read(tree / OUT / "content/development" / LONG / (arm + ".json"))
                content = {r["id"]: r["screen"] for r in c["rows"]}
                if len(content) != 224 or content.keys() != {
                    r["id"] for r in s["rows"]
                }:
                    raise ValueError(arm)
                passed = {
                    r["id"]: {
                        "strict": r["primary"],
                        "content": content[r["id"]],
                        "finished_content": content[r["id"]] and not r["capped"],
                    }
                    for r in s["rows"]
                }
                sources = [
                    *sorted((RAW / arm).glob("*.json")),
                    *(EXHIBITS / k / (arm + ".json") for k in PUBLISHERS),
                ]
                identity = {
                    read(p)["identity"]["model"]
                    for p in sorted((RAW / arm).glob("*.json"))
                }
                if len(identity) != 1:
                    raise ValueError("Different checkpoints across ordinary batches")
                publishers = {}
                seconds = {"ordinary": s["seconds"]}
                for k, n in zip(PUBLISHERS, (64, 52), strict=True):
                    d = read(EXHIBITS / k / (arm + ".json"))
                    if len(d["complete"]) != n or len(d["rows"]) != 4 * n:
                        raise ValueError(k)
                    root = (
                        OUT
                        / "generation"
                        / ("calculator-exhibits" if k == "exhibits" else k)
                        / "thinking/batch-8"
                        / arm
                    )
                    if {
                        read(p)["identity"]["model"] for p in root.glob("*.json")
                    } != identity:
                        raise ValueError("Different model on publisher jobs")
                    publishers[k] = sum(d["complete"].values())
                    seconds[k] = d["service_plus_delivery_seconds"]
                r = OUT / "retention-effects" / (arm + "-vs-base.json")
                prose = (
                    {k: 0.0 for k in ("books", "documentation")}
                    if arm == "base"
                    else (
                        {
                            k: x["nll_penalty"]
                            for k, x in read(r)["measurements"].items()
                        }
                        if r.exists()
                        else None
                    )
                )
                save(
                    DEST / (arm + ".json"),
                    {
                        "enrollment": digest(PIN),
                        "source_checkout": commit,
                        "inputs": {str(p): digest(p) for p in sources},
                        "published_model": identity.pop(),
                        "ordinary": passed,
                        "families": c["by_family"],
                        "publishers": publishers,
                        "seconds": seconds,
                        "prose": prose,
                    },
                )
    rows = {}
    for arm in arms:
        d = read(DEST / (arm + ".json"))
        if d["enrollment"] != digest(PIN):
            raise ValueError(arm)
        for p, sha in d["inputs"].items():
            if digest(Path(p)) != sha:
                raise ValueError(p)
        n = sum(d["publishers"].values())
        rows[arm] = {
            "seconds": sum(d["seconds"].values()),
            "parts": d["seconds"],
            "publishers": d["publishers"],
            **{
                k: n + sum(r[k] for r in d["ordinary"].values())
                for k in ("strict", "content", "finished_content")
            },
            "retention_qualified": d["prose"] is not None
            and max(d["prose"].values()) <= 0.10,
            "prose_penalty": d["prose"],
        }
    fronts = {}
    for measure in ("strict", "content", "finished_content"):
        for qualified in (False, True):
            fronts[measure + ("-retained" if qualified else "")] = frontier(
                {
                    a: {"seconds": r["seconds"], "correct": r[measure]}
                    for a, r in rows.items()
                    if not qualified or r["retention_qualified"]
                }
            )
    save(
        DEST / "result.json",
        {
            "enrollment": digest(PIN),
            "rows": rows,
            "frontiers": fronts,
            "planned_scaled": ARMS,
            "pending": [a for a in ARMS if a not in rows],
            "requests": 688,
            "jobs": 340,
        },
    )
    print(fronts, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("enroll", "measure"))
    enroll() if cli.parse_args().phase == "enroll" else measure()
