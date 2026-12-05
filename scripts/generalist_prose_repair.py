"""Fit and evaluate a source-balanced raw-prose repair of the shared table reader."""

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx_lm.tokenizer_utils import load

from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_anchor_workload import workload
from scripts.generalist_calculator_results import paired
from scripts.generalist_campaign import commands
from scripts.generalist_delivery_fit import positions
from scripts.generalist_filing_campaign import ARMS, CONTEXT, PARENT, grade_service
from scripts.generalist_filing_fit import PIN as PREVIOUS_PIN
from scripts.generalist_filing_fit import TRAIN as PREVIOUS
from scripts.generalist_fit import RELEASE
from scripts.generalist_material import DATA, EXT, OUT, ROOT, lines
from scripts.generalist_optimizer import train
from scripts.generalist_select import evidence
from scripts.generalist_trajectory_fit import trajectory_loss

SEED = 48109
TAG = "prose-repair-48109"
ARM = TAG + "-512-q8"
SOURCE = RELEASE / (ARMS[1].removesuffix("-q8") + ".safetensors")
DESIGN = ROOT / "prose-repair.md"
PIN = DESIGN.with_suffix(".json")
DATASET = DATA / "prose-repair.json"
FOLDER = OUT / "prose-repair"
EVAL_LIMIT = ("generalist-prose-repair-eval", 450)


def build():
    tok = load(local_snapshot())
    files = sorted((EXT / "source-balanced/train").glob("*.txt"))
    retention = DATA / "retention.json"
    registered = read(ROOT / "retention.json")
    held = {Path(p).name for p in registered["sources"]}
    if (
        len(files) != 64
        or held.intersection(p.name for p in files)
        or digest(retention) != registered["sha256"]
    ):
        raise ValueError("Unexpected book sources or retention material")
    if digest(PREVIOUS) != read(PREVIOUS_PIN)["training"]:
        raise ValueError("Changed prior verified sources")
    known = {tuple(r["p"]) for r in read(retention) if "p" in r}
    rng = random.Random(SEED)
    rows, books = [], {}
    for path in files:
        volume = path.read_text()
        books[str(path)] = digest(path)
        for part in range(4):
            start = int(len(volume) * (part + rng.uniform(0.2, 0.8)) / 4)
            start = volume.index(" ", start) + 1
            token = tok.encode(volume[start : start + 3000])[:160]
            prefix = tuple(token[:96])
            if len(token) != 160 or prefix in known:
                raise ValueError("Duplicate or incomplete book passage")
            known.add(prefix)
            rows.append(
                {
                    "source": path.stem,
                    "family": "raw-book",
                    "offset": start,
                    "compact": token[:96],
                    "a": token[96:],
                }
            )
    worlds, ordinary = defaultdict(list), defaultdict(list)
    for row in lines(PREVIOUS):
        if row["family"] in {"edited-report", "stable-cell"}:
            worlds[row["source"]].append(
                {k: v for k, v in row.items() if k != "filing"}
            )
        elif "proposal_id" not in row and row["family"] != "school-program":
            ordinary[row["family"]].append(row)
    if len(worlds) != 96 or len(ordinary) != 8:
        raise ValueError("Unexpected replay sources")
    for key in rng.sample(sorted(worlds), 32):
        group = worlds[key]
        if {(r["edition"], r["query"]) for r in group} != {
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
        } or len(group) != 4:
            raise ValueError(key)
        rows.extend(group)
    for key in sorted(ordinary):
        rows.extend(rng.sample(ordinary[key], 16))
    rng.shuffle(rows)
    if len(rows) != 512:
        raise ValueError("Incomplete repair schedule")
    counts = defaultdict(Counter)
    for row in rows:
        counts[row["family"]].update(
            updates=1,
            targets=len(positions(row)),
            shifted=len(row["compact"]) + len(row["a"]) - 1,
        )
    save(DATASET, rows)
    save(
        PIN,
        {
            "design": digest(DESIGN),
            "implementation": digest(Path(__file__)),
            "training": digest(DATASET),
            "parent": digest(SOURCE),
            "prior": digest(PREVIOUS_PIN),
            "books": books,
            "retention": digest(retention),
            "families": counts,
            "seed": SEED,
            "objective": digest(Path("scripts/generalist_trajectory_fit.py")),
            "positions": digest(Path("scripts/generalist_delivery_fit.py")),
        },
    )
    print(len(rows), counts, flush=True)


def fit():
    pin = read(PIN)
    for key, path in {
        "training": DATASET,
        "parent": SOURCE,
        "design": DESIGN,
        "implementation": Path(__file__),
        "objective": Path("scripts/generalist_trajectory_fit.py"),
        "positions": Path("scripts/generalist_delivery_fit.py"),
    }.items():
        if pin[key] != digest(path):
            raise ValueError(path)

    def prepare(model):
        grad = nn.value_and_grad(model, trajectory_loss)

        def compute(row):
            p, a = row["compact"], row["a"]
            selected = positions(row)
            loss, grads = grad(
                model,
                mx.array([p + a[:-1]]),
                mx.array([len(p) - 1 + i for i in selected]),
                mx.array([a[i] for i in selected]),
                mx.full((len(selected),), 1 / len(selected), dtype=mx.float32),
            )
            return (
                loss,
                grads,
                {
                    "source": row["source"],
                    "family": row["family"],
                    "targets": len(selected),
                    "shifted": len(p) + len(a) - 1,
                },
            )

        return compute

    train(
        tag=TAG,
        ident={"seed": SEED, "enrollment": digest(PIN), "parent": pin["parent"]},
        parent=SOURCE,
        rows=read(DATASET),
        until=512,
        pack_size=64,
        releases=(512,),
        log=FOLDER / "fit",
        group_budget=("generalist-prose-repair-fit", 178),
        prepare=prepare,
    )


def evaluate():
    run, grade = commands(Path("outputs/generalist-filing"), FOLDER / "commands.json")
    tag = ARM.removesuffix("-q8")
    run("recovery", tag)
    run("lineage_storage", tag)
    run("retention", ARM)
    run("retention_effects", ARM, "base")
    grade_service(ARM, run, grade)
    jobs, cost = workload(ARM)
    groups = read(CONTEXT / (ARM + ".json"))["complete"]
    comparisons = {}
    for who in ("base", PARENT, ARMS[1]):
        ref, _ = workload(who)
        comparisons[who] = {k: paired(v, ref[k]) for k, v in jobs.items()}
        comparisons[who]["expanded"] = paired(
            groups, read(CONTEXT / (who + ".json"))["complete"]
        )
    retained = evidence(ARM)
    save(
        FOLDER / "result.json",
        {
            "training": digest(PIN),
            "retention": retained,
            "workload": cost,
            "expanded": sum(groups.values()),
            "comparisons": comparisons,
            "eligible_for_replication": retained["prose_ok"]
            and all(v["interval"][0] > -0.03 for v in comparisons[ARMS[1]].values()),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("build", "fit", "evaluate"))
    {"build": build, "fit": fit, "evaluate": evaluate}[p.parse_args().phase]()
