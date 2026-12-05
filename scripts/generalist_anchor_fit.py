"""Recover ordinary delivery while rehearsing executable decisions in one shared reader."""

import argparse
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn

from loopqwen.episodic import project
from loopqwen.generalist_release import load_for_service
from loopqwen.io import digest, read, save
from loopqwen.research.distill_training import bucket_kl
from scripts.generalist_anchor_data import DESIGN, FIT_LIMIT, FOLDER, MODES, PIN, TRAIN
from scripts.generalist_delivery_fit import positions
from scripts.generalist_fit import BUDGET, RELEASE
from scripts.generalist_material import OUT, ROOT, lines
from scripts.generalist_optimizer import train
from scripts.middle_depth_budget import worker

SOFT = FOLDER / "teacher-packs"
TEACHER = RELEASE / "preference-12031-2048.safetensors"
PARENT = RELEASE / "calculator-program-12031-2048.safetensors"
PACK = 64


def corpus():
    pin = read(PIN)
    if pin["design"] != digest(DESIGN) or pin["training"] != digest(TRAIN):
        raise ValueError("Ordinary anchor cohort changed")
    return list(lines(TRAIN))


def identity():
    return dict(
        data=digest(TRAIN),
        design=digest(DESIGN),
        gradient_design=digest(ROOT / "ordinary-anchor-gradients.md"),
        parent=digest(PARENT),
        teacher=digest(TEACHER),
        implementation=digest(Path(__file__)),
        positions=digest(Path("scripts/generalist_delivery_fit.py")),
        kl=digest(Path("loopqwen/research/distill_training.py")),
        runtime=digest(Path("loopqwen/generalist.py")),
    )


def soft():
    rows = corpus()
    ident = identity()
    with worker(
        "fit", "ordinary-anchor/soft", root=OUT, budgets=BUDGET, group_budget=FIT_LIMIT
    ) as guard:
        model, _ = load_for_service(candidate=True, weights=TEACHER, bits=8)
        packs = {}
        n = sampled = 0
        for offset in range(0, len(rows), PACK):
            path = SOFT / f"{offset:04d}.json"
            if not path.exists():
                entries = []
                for r in rows[offset : offset + PACK]:
                    guard()
                    pos = positions(r)
                    chosen = (
                        [
                            pos[i * (len(pos) - 1) // (min(16, len(pos)) - 1)]
                            for i in range(min(16, len(pos)))
                        ]
                        if len(pos) > 1
                        else pos
                    )
                    item = dict(
                        positions=[],
                        ids=[],
                        mass=[],
                        sampled=len(chosen) if r["anchor"] else 0,
                    )
                    if r["anchor"]:
                        x = mx.array([r["p"] + r["a"][:-1]])
                        at = mx.array([len(r["p"]) - 1 + i for i in chosen])
                        logits = project(model.text, model.hidden(x)[0, at]).astype(
                            mx.float32
                        )
                        top = mx.argpartition(-logits, 7, axis=-1)[:, :8]
                        probs = mx.exp(
                            mx.take_along_axis(logits, top, axis=-1)
                            - mx.logsumexp(logits, axis=-1, keepdims=True)
                        )
                        best = mx.argmax(logits, axis=-1)
                        for i, token, ids, mass in zip(
                            chosen,
                            best.tolist(),
                            top.tolist(),
                            probs.tolist(),
                            strict=True,
                        ):
                            if token == r["a"][i]:
                                item["positions"].append(i)
                                item["ids"].append(ids)
                                item["mass"].append(mass)
                    entries.append(item)
                save(path, dict(identity=ident, offset=offset, rows=entries))
            pack = read(path)
            if (
                pack["identity"] != ident
                or pack["offset"] != offset
                or len(pack["rows"]) != PACK
            ):
                raise ValueError("Incompatible teacher cache")
            packs[str(path)] = digest(path)
            sampled += sum(r["sampled"] for r in pack["rows"])
            n += sum(len(r["positions"]) for r in pack["rows"])
            print("soft", offset + PACK, n, flush=True)
    if not n:
        raise ValueError("No eligible parent predictions")
    save(
        FOLDER / "teacher.json",
        dict(
            identity=ident,
            packs=packs,
            selected=n,
            sampled=sampled,
            bytes=sum(Path(p).stat().st_size for p in packs),
        ),
    )


def objective(net, x, indices, labels, soft_positions, ids, mass, weight):
    logits = project(net.text, net.hidden(x)[0, indices]).astype(mx.float32)
    ce = nn.losses.cross_entropy(logits, labels).mean()
    kl = (
        bucket_kl(logits[soft_positions], ids, mass, 1.0)
        if soft_positions.size
        else mx.array(0.0)
    )
    return ce + weight * kl, ce, kl


def fit(mode, until):
    rows = corpus()
    teacher = read(FOLDER / "teacher.json")
    ident = identity()
    if teacher["identity"] != ident:
        raise ValueError("Different reference distribution")
    for offset in range(0, len(rows), PACK):
        path = SOFT / f"{offset:04d}.json"
        if digest(path) != teacher["packs"][str(path)]:
            raise ValueError(path)
        for row, ref in zip(
            rows[offset : offset + PACK], read(path)["rows"], strict=True
        ):
            row["soft"] = ref
    ident.update(mode=mode, seed=12031, labels=digest(FOLDER / "teacher.json"))

    first_soft = {}
    for row in rows:
        if row["soft"]["positions"]:
            first_soft.setdefault(row["family"], row)

    def prepare(model):
        gradient = nn.value_and_grad(model, objective)

        def gradient_magnitudes(arguments, weight):
            mx.synchronize()
            began = time.monotonic()
            norms = {}
            for term, ix in (("positive_l2", 1), ("kl_l2", 2)):

                def component(net, *args):
                    return objective(net, *args, weight)[ix]

                _, grads = nn.value_and_grad(model, component)(model, *arguments)
                _, norm = optim.clip_grad_norm(grads, 1)
                norms[term] = float(norm)
                del grads
            ratio = (
                norms["kl_l2"] / norms["positive_l2"] if norms["positive_l2"] else None
            )
            return dict(
                **norms,
                kl_over_positive=ratio,
                weighted_ratio=weight * ratio if ratio is not None else None,
                seconds=time.monotonic() - began,
            )

        def compute(r):
            pos = positions(r)
            ref = r["soft"]
            x = mx.array([r["p"] + r["a"][:-1]])
            arguments = (
                x,
                mx.array([len(r["p"]) - 1 + i for i in pos]),
                mx.array([r["a"][i] for i in pos]),
                mx.array([pos.index(i) for i in ref["positions"]], dtype=mx.int32),
                mx.array(ref["ids"], dtype=mx.int32),
                mx.array(ref["mass"], dtype=mx.float32),
            )
            weight = float(mode == "anchored")
            loss, grads = gradient(model, *arguments, weight)
            total, ce, kl = loss
            mx.eval(total, ce, kl)
            diagnostics = {}
            if r is first_soft.get(r["family"]):
                mx.eval(grads)
                diagnostics["gradient_components"] = gradient_magnitudes(
                    arguments, weight
                )
            return (
                total,
                grads,
                dict(
                    **diagnostics,
                    source=r["source"],
                    family=r["family"],
                    positive=float(ce),
                    kl=float(kl),
                    targets=len(pos),
                    soft_targets=len(ref["positions"]),
                    sequence=x.shape[1],
                ),
            )

        return compute

    train(
        tag=f"anchor-{mode}-12031",
        ident=ident,
        parent=PARENT,
        rows=rows,
        until=until,
        pack_size=PACK,
        releases=(1024,),
        log=FOLDER / "fit",
        group_budget=FIT_LIMIT,
        prepare=prepare,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("soft", *MODES))
    parser.add_argument("--until", type=int, default=1024)
    args = parser.parse_args()
    if args.mode == "soft":
        soft()
    else:
        fit(args.mode, args.until)
