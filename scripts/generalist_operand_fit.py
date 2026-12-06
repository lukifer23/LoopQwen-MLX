"""Compare identical native loop training with and without public operand alignment."""

import argparse
import math
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten

from loopqwen.episodic import project
from loopqwen.io import digest, read, save
from scripts.generalist_delivery_fit import positions
from scripts.generalist_fit import BUDGET, load_native
from scripts.generalist_operand_data import (
    DESIGN,
    FIT,
    FOLDER,
    MODES,
    OUT,
    PIN,
    SEEDS,
    SOURCE,
    TRAIN,
    ranked,
    schedule,
)
from scripts.generalist_optimizer import train
from scripts.generalist_technical_rehearsal import prepare as ordinary
from scripts.generalist_trajectory_fit import trajectory_loss
from scripts.middle_depth_budget import worker


def alignment(hidden, keys, at, positive):
    def unit(x):
        x = x.astype(mx.float32)
        return x * mx.rsqrt(mx.maximum(mx.sum(x * x, axis=-1, keepdims=True), 1e-12))

    scores = (unit(hidden[at]) @ unit(hidden[keys]).T) / 0.10
    selected = mx.where(positive, scores, -mx.inf)
    loss = (mx.logsumexp(scores, axis=-1) - mx.logsumexp(selected, axis=-1)).mean()
    hit = mx.take_along_axis(
        positive, mx.argmax(scores, axis=-1)[:, None], axis=-1
    ).mean()
    return loss, hit


def loss(model, x, select, labels, weights, keys, at, positive, c):
    hidden = model.hidden(x)[0]
    ce = mx.sum(
        nn.losses.cross_entropy(
            project(model.text, hidden[select]).astype(mx.float32), labels
        )
        * weights
    )
    ptr, hit = alignment(hidden, keys, at, positive)
    return ce + c * ptr, ce, ptr, hit


def args(r):
    p, a = r["compact"], r["a"]
    chosen = positions(r)
    return (
        mx.array([p + a[:-1]]),
        mx.array([len(p) - 1 + i for i in chosen]),
        mx.array([a[i] for i in chosen]),
        mx.full((len(chosen),), 1 / len(chosen), dtype=mx.float32),
        mx.array(r["keys"]),
        mx.array([u["at"] for u in r["uses"]]),
        mx.array([u["positive"] for u in r["uses"]]),
    )


def checked(seed):
    pin = read(PIN)
    for p, h in [
        (DESIGN, pin["design"]),
        (TRAIN, pin["training"]),
        *((Path(s), v) for s, v in pin["inputs"].items()),
    ]:
        if digest(p) != h:
            raise ValueError(p)
    rows = schedule(seed)
    if ranked([ranked(r) for r in rows]) != pin["orders"][str(seed)]:
        raise ValueError("Different order")
    return rows


def qualify():
    seed = SEEDS[0]
    r = next(r for r in checked(seed) if r.get("uses"))
    with worker(
        "fit",
        "operand-alignment-native-check",
        root=OUT,
        budgets=BUDGET,
        group_budget=FIT,
    ):
        model, _ = load_native(candidate=True, weights=SOURCE, seed=seed)
        model.train()
        a = args(r)
        (total, ce, ptr, hit), g = nn.value_and_grad(model, loss)(model, *a, 0.25)
        hard, h = nn.value_and_grad(model, trajectory_loss)(model, *a[:4])
        trees = [dict(tree_flatten(t)) for t in (g, h)]
        if trees[0].keys() != trees[1].keys():
            raise ValueError("Gradient structure differs")
        gd = [
            trees[0][k].astype(mx.float32) - trees[1][k].astype(mx.float32)
            for k in trees[0]
        ]
        diff = float(mx.sqrt(sum(mx.sum(v * v) for v in gd)))
        values = [float(t) for t in (total, ce, ptr, hit, hard)]
        if not (
            all(math.isfinite(v) for v in [*values, diff])
            and abs(values[1] - values[4]) < 2e-5
            and diff > 0
            and values[2] > 0
        ):
            raise ValueError((values, diff))
        save(
            FOLDER / "qualification.json",
            {
                "enrollment": digest(PIN),
                "source": r["source"],
                "losses": values,
                "weighted_gradient_difference_l2": diff,
                "positions": len(r["uses"]),
                "public_mentions": len(r["keys"]),
            },
        )
        print(values, diff, flush=True)


def fit(mode, seed, until):
    rows = checked(seed)
    qual = FOLDER / "qualification.json"
    if read(qual)["enrollment"] != digest(PIN):
        raise ValueError(qual)
    c = 0.25 if mode == "aligned" else 0.0

    def prepare(model):
        hard = ordinary(model)
        grad = nn.value_and_grad(model, loss)

        def compute(r):
            if not r.get("uses"):
                return hard(r)
            (val, ce, pt, hit), g = grad(model, *args(r), c)
            return (
                val,
                g,
                {
                    "source": r["source"],
                    "family": r["family"],
                    "targets": len(positions(r)),
                    "shifted": len(r["compact"]) + len(r["a"]) - 1,
                    "ce": float(ce),
                    "pointer": float(pt),
                    "accuracy": float(hit),
                    "choices": len(r["uses"]),
                },
            )

        return compute

    train(
        tag=f"operand-{mode}-{seed}",
        ident={
            "enrollment": digest(PIN),
            "qualification": digest(qual),
            "seed": seed,
            "coefficient": c,
        },
        parent=SOURCE,
        rows=rows,
        until=until,
        pack_size=64,
        releases=(1536,),
        log=FOLDER / "fit",
        group_budget=FIT,
        prepare=prepare,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("qualify", *MODES))
    cli.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    cli.add_argument("--until", type=int, default=1536)
    a = cli.parse_args()
    qualify() if a.mode == "qualify" else fit(a.mode, a.seed, a.until)
