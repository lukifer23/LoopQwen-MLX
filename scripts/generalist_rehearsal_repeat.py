"""Independently repeat the positive continuation on shuffled source-bound training rows."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import mlx.core as mx
from mlx import nn

from loopqwen.io import digest, read, save
from scripts.generalist_anchor_data import FOLDER, TRAIN
from scripts.generalist_anchor_fit import PACK, PARENT, SOFT, corpus, objective
from scripts.generalist_campaign import commands
from scripts.generalist_delivery_fit import positions
from scripts.generalist_material import ROOT
from scripts.generalist_optimizer import train

SEED = 28019
TAG = "rehearsal-positive-28019"
ARM = TAG + "-1024-q8"
DESIGN = ROOT / "rehearsal-repeat.md"
PIN = ROOT / "rehearsal-repeat.json"
FIT_LIMIT = ("generalist-rehearsal-repeat-fit", 550)
EVAL_LIMIT = ("generalist-rehearsal-repeat-eval", 500)


def material():
    rows = corpus()
    teacher = FOLDER / "teacher.json"
    ref = read(teacher)
    for offset in range(0, len(rows), PACK):
        pack = SOFT / f"{offset:04d}.json"
        if digest(pack) != ref["packs"][str(pack)]:
            raise ValueError("Different source teacher pack")
        for idx, soft in enumerate(read(pack)["rows"], offset):
            rows[idx].update(soft=soft, original_index=idx)
    random.Random(SEED).shuffle(rows)
    order = [r["original_index"] for r in rows]
    if sorted(order) != list(range(1024)):
        raise ValueError("Repetition lost a scheduled training row")
    return rows, dict(seed=SEED, design=digest(DESIGN), data=digest(TRAIN), parent=digest(PARENT),
        teacher=digest(teacher), order=hashlib.sha256(json.dumps(order).encode()).hexdigest(),
        objective=digest(Path("scripts/generalist_anchor_fit.py")),
        positions=digest(Path("scripts/generalist_delivery_fit.py")), implementation=digest(Path(__file__)))


def fit(until):
    rows, ident = material()
    if ident != read(PIN):
        raise ValueError("Repetition differs from the enrolled continuation")

    def prepare(model):
        grad = nn.value_and_grad(model, objective)

        def compute(row):
            sel = positions(row)
            ref = row["soft"]
            x = mx.array([row["p"] + row["a"][:-1]])
            losses, gradients = grad(model, x, mx.array([len(row["p"]) - 1 + i for i in sel]),
                mx.array([row["a"][i] for i in sel]),
                mx.array([sel.index(i) for i in ref["positions"]], dtype=mx.int32),
                mx.array(ref["ids"], dtype=mx.int32), mx.array(ref["mass"], dtype=mx.float32), 0.0)
            total, ce, kl = losses
            mx.eval(total, ce, kl)
            return total, gradients, dict(original_index=row["original_index"], family=row["family"],
                source=row["source"], targets=len(sel), soft_targets=len(ref["positions"]), sequence=x.shape[1],
                positive=float(ce), kl=float(kl))
        return compute

    train(tag=TAG, ident=ident, parent=PARENT, rows=rows, until=until, pack_size=PACK, releases=(1024,),
          log=FOLDER / "fit", group_budget=FIT_LIMIT, prepare=prepare)


def campaign():
    from scripts.generalist_anchor_campaign import PROGRAM, PROTOCOL
    from scripts.generalist_calculator_results import PARENT as preference
    run, grade = commands(Path("outputs/generalist-rehearsal"), FOLDER / "repeat-commands.json")
    run("rehearsal_repeat", "fit")
    run("recovery", ARM.removesuffix("-q8"))
    run("lineage_storage", ARM.removesuffix("-q8"))
    for protocol in ("thinking", "thinking-long"):
        grade(ARM, protocol)
        for control in ("base", preference):
            run("compare", ARM, "development", "--control", control, "--protocol", protocol)
    run("calculator_results", "ordinary", "--arm", ARM)
    for script in ("score", "content"):
        run(script, ARM, "development", "--protocol", PROTOCOL)
    for control in ("base", preference, PROGRAM):
        run("compare", ARM, "development", "--control", control, "--protocol", PROTOCOL)
    for split, phase in (("calculator-exhibits", "exhibits"), ("calculator-tatqa", "transfer")):
        run("evaluate", ARM, split)
        run("calculator_results", phase, "--arm", ARM)
    run("retention", ARM)
    run("retention_effects", ARM, "base")
    run("anchor_workload")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("enroll", "fit", "run"))
    parser.add_argument("--until", type=int, default=1024)
    args = parser.parse_args()
    if args.phase == "enroll":
        save(PIN, material()[1])
    elif args.phase == "fit":
        fit(args.until)
    else:
        campaign()
