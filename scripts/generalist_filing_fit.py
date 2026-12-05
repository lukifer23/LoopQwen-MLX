"""Fit matched continuations of the executable reader with compact or full filing evidence."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx_lm.tokenizer_utils import load

from loopqwen.generalist_cli import prompt_ids
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_anchor_data import PIN as ORDINARY_PIN
from scripts.generalist_anchor_data import TRAIN as ORDINARY
from scripts.generalist_calculator_data import PANEL
from scripts.generalist_calculator_data import PIN as CALCULATOR_PIN
from scripts.generalist_calculator_data import TRAIN as PROGRAMS
from scripts.generalist_delivery_fit import positions
from scripts.generalist_fit import RELEASE
from scripts.generalist_material import DATA, EXT, OUT, ROOT, lines
from scripts.generalist_optimizer import train
from scripts.generalist_trajectory_fit import trajectory_loss

MODES = ("filing", "compact")
ARMS = ("filing-narrative-37003-1024-q8", "filing-compact-37003-1024-q8")
DESIGN = ROOT / "filing-context-fit.md"
PIN = DESIGN.with_suffix(".json")
TRAIN = DATA / "filing-context-fit.jsonl"
FOLDER = OUT / "filing-context-fit"
PARENT = RELEASE / "anchor-positive-12031-1024.safetensors"
EVAL_LIMIT = ("generalist-filing-context-eval", 1150)
SEED = 37003


def build():
    if (
        digest(ORDINARY) != read(ORDINARY_PIN)["training"]
        or digest(PROGRAMS) != read(CALCULATOR_PIN)["training"]
    ):
        raise ValueError("Prior training stream changed")
    prior = list(lines(ORDINARY))
    seen = {r["source"] for r in prior if r["family"] == "edited-report"}
    archive = OUT / "calculator-learning/training-exhibits.json"
    if (
        digest(archive) != read(CALCULATOR_PIN)["training_worlds"]
        or digest(PANEL) != read(CALCULATOR_PIN)["evaluation"]
    ):
        raise ValueError("Training or assessment worlds changed")
    worlds = [w for w in read(archive)["worlds"] if w["id"] not in seen]
    if len(worlds) != 96 or {w["company"] for w in worlds} & {
        w["company"] for w in read(PANEL)["worlds"]
    }:
        raise ValueError("Incorrect or overlapping company selection")
    ids = {w["id"] for w in worlds}
    filings = {}
    parts = {}
    for split in ("train", "dev", "test"):
        path = EXT / "finqa" / (split + ".json")
        parts[split] = digest(path)
        for r in read(path):
            if r["id"] in ids:
                if r["id"] in filings:
                    raise ValueError("Duplicate filing")
                filings[r["id"]] = "\n".join(r["pre_text"] + r["post_text"]).strip()
    programs = {
        (r["id"], r["edition"], r["query"]): r
        for r in lines(PROGRAMS)
        if r["family"] in {"edited-report", "stable-cell"}
    }
    tok = load(local_snapshot())
    rows = []
    for w in worlds:
        for f in w["forks"]:
            case = programs[(w["id"], f["edition"], f["query"])]
            if (
                f["gold"] != case["gold"]
                or f["steps"] != case["steps"]
                or prompt_ids(tok, f["prompt"], False) != case["p"]
            ):
                raise ValueError("Source question, executable label or tokens differ")
            if not filings[w["id"]]:
                raise ValueError("Missing source narrative")
            prompt = (
                "Context from the original filing. The displayed exhibit governs this question.\n"
                + filings[w["id"]]
                + "\n\n"
                + f["prompt"]
            )
            rows.append(
                {
                    "source": w["id"],
                    "family": case["family"],
                    "edition": f["edition"],
                    "query": f["query"],
                    "compact": case["p"],
                    "filing": prompt_ids(tok, prompt, False),
                    "a": case["program"],
                }
            )
    selected = [
        r for r in prior if "proposal_id" in r or r["family"] == "school-program"
    ]
    natural = defaultdict(list)
    for r in prior:
        if (
            r["family"] not in {"edited-report", "stable-cell", "school-program"}
            and "proposal_id" not in r
        ):
            natural[r["family"]].append(r)
    if len(natural) != 8 or len(selected) != 245:
        raise ValueError("Different rehearsal composition")
    order = lambda r: hashlib.sha256(json.dumps(r["p"]).encode()).digest()
    pools = [sorted(v, key=order) for _, v in sorted(natural.items())]
    selected.extend(pools[i % 8][i // 8] for i in range(395))
    for r in selected:
        rows.append(
            {
                **{
                    k: v
                    for k, v in r.items()
                    if k
                    in {"source", "family", "a", "member", "difference", "proposal_id"}
                },
                "compact": r["p"],
            }
        )
    random.Random(SEED).shuffle(rows)
    if len(rows) != 1024:
        raise ValueError("Incomplete shared training stream")
    counts = defaultdict(Counter)
    lengths = {m: [] for m in MODES}
    tmp = TRAIN.with_suffix(".tmp")
    with tmp.open("w") as out:
        for r in rows:
            pos = positions(r)
            counts[r["family"]].update(cases=1, targets=len(pos), response=len(r["a"]))
            for mode in MODES:
                n = len(r.get(mode, r["compact"])) + len(r["a"]) - 1
                lengths[mode].append(n)
                counts[r["family"]][mode + "_shifted"] += n
            out.write(json.dumps(r, separators=(",", ":")) + "\n")
    tmp.replace(TRAIN)
    save(
        PIN,
        {
            "design": digest(DESIGN),
            "training": digest(TRAIN),
            "previous": digest(ORDINARY),
            "worlds": digest(archive),
            "teacher_decisions": digest(OUT / "strong-content/disagreements.json"),
            "programs": digest(PROGRAMS),
            "source_parts": parts,
            "parent": digest(PARENT),
            "companies": len({w["company"] for w in worlds}),
            "pages": len(worlds),
            "families": counts,
            "lengths": {m: sorted(v) for m, v in lengths.items()},
            "seed": SEED,
            "implementation": digest(Path(__file__)),
            "objective": digest(Path("scripts/generalist_trajectory_fit.py")),
            "positions": digest(Path("scripts/generalist_delivery_fit.py")),
        },
    )
    print(len(rows), {m: sum(v) for m, v in lengths.items()})


def fit(mode, until):
    pin = read(PIN)
    if (
        pin["training"] != digest(TRAIN)
        or pin["design"] != digest(DESIGN)
        or pin["parent"] != digest(PARENT)
        or pin["implementation"] != digest(Path(__file__))
        or pin["objective"] != digest(Path("scripts/generalist_trajectory_fit.py"))
        or pin["positions"] != digest(Path("scripts/generalist_delivery_fit.py"))
    ):
        raise ValueError("Changed filing continuation")
    rows = list(lines(TRAIN))

    def prepare(model):
        gradient = nn.value_and_grad(model, trajectory_loss)

        def compute(r):
            p = r.get(mode, r["compact"])
            selected = positions(r)
            loss, grad = gradient(
                model,
                mx.array([p + r["a"][:-1]]),
                mx.array([len(p) - 1 + i for i in selected]),
                mx.array([r["a"][i] for i in selected]),
                mx.full((len(selected),), 1 / len(selected), dtype=mx.float32),
            )
            return (
                loss,
                grad,
                {
                    "source": r["source"],
                    "family": r["family"],
                    "edition": r.get("edition"),
                    "query": r.get("query"),
                    "sequence": len(p) + len(r["a"]) - 1,
                    "targets": len(selected),
                },
            )

        return compute

    tag = ARMS[MODES.index(mode)].removesuffix("-1024-q8")
    train(
        tag=tag,
        ident={
            "seed": SEED,
            "mode": mode,
            "enrollment": digest(PIN),
            "parent": pin["parent"],
        },
        parent=PARENT,
        rows=rows,
        until=until,
        pack_size=64,
        releases=(1024,),
        log=FOLDER / "fit",
        group_budget=(
            "generalist-filing-context-" + mode,
            800 if mode == "filing" else 460,
        ),
        prepare=prepare,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("build", *MODES))
    p.add_argument("--until", type=int, default=1024)
    a = p.parse_args()
    build() if a.phase == "build" else fit(a.phase, a.until)
