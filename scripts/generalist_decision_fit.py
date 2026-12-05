"""Fit a shared reader with exact hard rehearsal and a second loss on certified free trajectories."""

import argparse
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_map

from loopqwen.episodic import project
from loopqwen.io import digest, read
from loopqwen.research.distill_training import bucket_kl
from scripts.generalist_decision_teacher import (
    FOLDER,
    LIMIT,
    PIN,
    SEEDS,
    SOURCE,
    checked,
    key,
    schedule,
)
from scripts.generalist_delivery_fit import positions
from scripts.generalist_optimizer import train
from scripts.generalist_trajectory_fit import trajectory_loss


def soft_loss(model, x, at, ids, mass):
    logits = project(model.text, model.hidden(x)[0, at]).astype(mx.float32)
    return bucket_kl(logits, ids, mass, 1.0)


def fit(seed, until):
    checked()
    cache = read(FOLDER / "teacher.json")
    if cache["enrollment"] != digest(PIN):
        raise ValueError("Teacher cohort differs")
    accepted = {}
    for name, sha in cache["packs"].items():
        if digest(Path(name)) != sha:
            raise ValueError(name)
        for e in read(name)["rows"]:
            if e["accepted"]:
                accepted[e["key"]] = e
    if len(accepted) != sum(cache["accepted"].values()):
        raise ValueError("Missing certified decisions")
    rows = read(schedule(seed))
    for r in rows:
        r["teacher"] = accepted.get(key(r))

    def prepare(model):
        hard_grad = nn.value_and_grad(model, trajectory_loss)
        soft_grad = nn.value_and_grad(model, soft_loss)
        sampled = set()

        def compute(row):
            p, a = row["compact"], row["a"]
            chosen = positions(row)
            ce, grad = hard_grad(
                model,
                mx.array([p + a[:-1]]),
                mx.array([len(p) - 1 + i for i in chosen]),
                mx.array([a[i] for i in chosen]),
                mx.full((len(chosen),), 1 / len(chosen), dtype=mx.float32),
            )
            ref = row["teacher"]
            kl = mx.array(0.0)
            n = 0
            extra = {}
            if ref is not None:
                mx.eval(ce, grad)
                slot = ref["positions"]
                n = len(slot)
                kl, sg = soft_grad(
                    model,
                    mx.array([p + ref["tokens"][:-1]]),
                    mx.array([len(p) - 1 + i for i in slot]),
                    mx.array(ref["top"]),
                    mx.array(ref["mass"], dtype=mx.float32),
                )
                if row["family"] not in sampled:
                    _, hard_norm = optim.clip_grad_norm(grad, 1)
                    _, soft_norm = optim.clip_grad_norm(sg, 1)
                    extra["gradient_norms"] = {
                        "hard": float(hard_norm),
                        "soft": float(soft_norm),
                        "weighted_ratio": 2 * float(soft_norm) / float(hard_norm)
                        if float(hard_norm)
                        else None,
                    }
                    sampled.add(row["family"])
                grad = tree_map(lambda g, s: g + 2 * s, grad, sg)
            return (
                ce + 2 * kl,
                grad,
                {
                    "source": row["source"],
                    "family": row["family"],
                    "targets": len(chosen),
                    "shifted": len(p) + len(a) - 1,
                    "hard": float(ce),
                    "kl": float(kl),
                    "soft_targets": n,
                    "extra_shifted": len(p) + len(ref["tokens"]) - 1 if ref else 0,
                    **extra,
                },
            )

        return compute

    train(
        tag=f"preserved-{seed}",
        ident={
            "seed": seed,
            "enrollment": digest(PIN),
            "training": digest(schedule(seed)),
            "teacher": digest(FOLDER / "teacher.json"),
            "parent": digest(SOURCE),
        },
        parent=SOURCE,
        rows=rows,
        until=until,
        pack_size=64,
        releases=(512,),
        log=FOLDER / "fit",
        group_budget=LIMIT,
        prepare=prepare,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("seed", choices=SEEDS, type=int)
    cli.add_argument("--until", type=int, default=512)
    args = cli.parse_args()
    fit(**vars(args))
