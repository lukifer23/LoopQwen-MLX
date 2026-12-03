"""Fit shared scalar and program readers on matched numeric and natural requests."""

import argparse
import random
from pathlib import Path

import mlx.core as mx
from mlx import nn

from loopqwen.io import digest, read
from scripts.generalist_calculator_data import DESIGN, PIN, TRAIN
from scripts.generalist_fit import RELEASE
from scripts.generalist_material import OUT, lines
from scripts.generalist_optimizer import train
from scripts.generalist_trajectory_fit import positions_by_part, trajectory_loss

PACK = 64
FIT_BUDGET = ("generalist-calculator-learning-fit", 3600)
EVAL_BUDGET = ("generalist-calculator-learning-eval", 1800)


def targets(row, mode):
    a = row["answer"] if "answer" in row else row[mode]
    boundary = row.get("boundary") if "answer" in row else a.index(248069)
    key = row["id"] + "/" + str(row.get("edition")) + "/" + str(row.get("query"))
    if boundary is None or boundary == 0:
        rng = random.Random("program-final/" + key)
        pos = sorted(rng.sample(range(len(a)), min(64, len(a))))
        return a, pos, [1 / len(pos)] * len(pos), 0
    work, final = positions_by_part({"a": a, "boundary": boundary, "prompt_hash": key})
    return (
        a,
        work + final,
        [0.5 / len(work)] * len(work) + [0.5 / len(final)] * len(final),
        len(work),
    )


def fit(mode, until=2048):
    pin = read(PIN)
    if (
        pin["design"] != digest(DESIGN)
        or pin["training"] != digest(TRAIN)
        or until % PACK
        or not PACK <= until <= 2048
    ):
        raise ValueError("Unregistered training cohort or horizon")
    rows = list(lines(TRAIN))
    if len(rows) != 2048:
        raise ValueError("Incomplete training cohort")
    tag = f"calculator-{mode}-12031"
    parent = RELEASE / "preference-12031-2048.safetensors"
    ident = {
        "mode": mode,
        "seed": 12031,
        "parent": digest(parent),
        "cohort": pin["training"],
        "design": pin["design"],
        "implementation": digest(Path(__file__)),
        "objective": digest(Path("scripts/generalist_trajectory_fit.py")),
        "runtime": digest(Path("loopqwen/generalist.py")),
    }

    def prepare(model):
        grad_fn = nn.value_and_grad(model, trajectory_loss)

        def compute(row):
            a, positions, weights, work = targets(row, mode)
            p = row["p"]
            loss, grad = grad_fn(
                model,
                mx.array([p + a[:-1]]),
                mx.array([len(p) - 1 + i for i in positions]),
                mx.array([a[i] for i in positions]),
                mx.array(weights, dtype=mx.float32),
            )
            return (
                loss,
                grad,
                {
                    "source": row["id"],
                    "edition": row.get("edition"),
                    "query": row.get("query"),
                    "family": row["family"],
                    "sequence": len(p) + len(a) - 1,
                    "work_targets": work,
                    "final_targets": len(positions) - work,
                },
            )

        return compute

    train(
        tag=tag,
        ident=ident,
        parent=parent,
        rows=rows,
        until=until,
        pack_size=PACK,
        releases=(2048,),
        log=OUT / "calculator-learning/fit",
        group_budget=FIT_BUDGET,
        prepare=prepare,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["program", "scalar"])
    cli.add_argument("--until", type=int, default=2048)
    fit(**vars(cli.parse_args()))
