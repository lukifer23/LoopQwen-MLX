"""Fit the same public replies with and without a source-conditioned margin."""

import argparse
import random
from pathlib import Path

import mlx.core as mx
from mlx import nn

from loopqwen.episodic import project
from loopqwen.io import digest, read
from scripts.generalist_delivery_data import DESIGN, PIN, TRAIN
from scripts.generalist_fit import RELEASE
from scripts.generalist_material import OUT, lines
from scripts.generalist_optimizer import train

FIT_LIMIT = ("generalist-grounded-delivery-fit", 3960)
EVAL_LIMIT = ("generalist-grounded-delivery-eval", 2160)
FOLDER = OUT / "grounded-delivery"


def positions(row):
    a = row["a"]
    size = min(len(a), 64)
    required = {len(a) - 1, max(0, len(a) - 2)}
    if 248069 in a:
        cut = a.index(248069)
        required.add(cut)
        # The native closing marker is followed by a separate newline token.
        # Keep the first body token even when the answer follows a long rationale.
        first = cut + 1
        while first < len(a) - 1 and a[first] in (198, 271):
            first += 1
        required.add(min(first, len(a) - 1))
    if "difference" in row:
        required.add(row["difference"])
    key = (row["family"], row["source"], row.get("member"), row.get("window"))
    rng = random.Random(repr(key))
    rest = [j for j in range(len(a)) if j not in required]
    return sorted(required.union(rng.sample(rest, size - len(required))))


def paired_loss(model, tokens, select, labels, position, alternative, weight):
    hidden = model.hidden(tokens)[0, select]
    scores = project(model.text, hidden).astype(mx.float32)
    positive = nn.losses.cross_entropy(scores, labels).mean()
    margin = scores[position, labels[position]] - scores[position, alternative]
    penalty = mx.logaddexp(mx.array(0.0), 1.0 - margin)
    return positive + weight * penalty, positive, margin, penalty


def fit(mode, seed, until):
    pin = read(PIN)
    if digest(TRAIN) != pin["sha256"] or digest(DESIGN) != pin["design"]:
        raise ValueError("Fitting cohort changed")
    rows = list(lines(TRAIN))
    if seed != 12031:
        for i in range(0, len(rows), 16):
            chunk = rows[i : i + 16]
            random.Random(f"delivery/{seed}/{i}").shuffle(chunk)
            rows[i : i + 16] = chunk
    parent = RELEASE / f"preference-{seed}-2048.safetensors"
    identity = {
        "mode": mode,
        "seed": seed,
        "parent": digest(parent),
        "cohort": pin["sha256"],
        "design": pin["design"],
        "implementation": digest(Path(__file__)),
        "runtime": digest(Path("loopqwen/generalist.py")),
    }

    def prepare(model):
        calculate = nn.value_and_grad(model, paired_loss)

        def compute(row):
            p, a = row["p"], row["a"]
            pos = positions(row)
            paired = "difference" in row
            j = pos.index(row["difference"]) if paired else 0
            alternate = row["other_token"] if paired else a[pos[j]]
            weight = 0.25 if paired and mode == "contrast" else 0.0
            (loss, ce, gap, penalty), grads = calculate(
                model,
                mx.array([p + a[:-1]]),
                mx.array([len(p) - 1 + k for k in pos]),
                mx.array([a[k] for k in pos]),
                j,
                alternate,
                weight,
            )
            mx.eval(ce, gap, penalty)
            record = {
                "source": row["source"],
                "family": row["family"],
                "targets": len(pos),
                "sequence": len(p) + len(a) - 1,
                "positive_ce": float(ce),
            }
            if paired:
                record.update(
                    member=row["member"],
                    margin=float(gap),
                    penalty=float(penalty),
                    coefficient=weight,
                )
            return loss, grads, record

        return compute

    train(
        tag=f"delivery-{mode}-{seed}",
        ident=identity,
        parent=parent,
        rows=rows,
        until=until,
        pack_size=64,
        releases=(2048,),
        log=FOLDER / "fit",
        group_budget=FIT_LIMIT,
        prepare=prepare,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("positive", "contrast"))
    cli.add_argument("--seed", type=int, choices=(12031, 28019), default=12031)
    cli.add_argument("--until", type=int, default=2048)
    fit(**vars(cli.parse_args()))
