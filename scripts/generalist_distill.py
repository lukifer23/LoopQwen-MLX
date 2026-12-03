"""Teacher-force broad training records and fit the same Base-origin recurrent student."""

import argparse
import math
import random
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
from loopqwen.episodic import project
from loopqwen.generalist import load_native
from loopqwen.io import read, save, digest
from loopqwen.research.projected_distillation import tutor
from loopqwen.research.distill_training import bucket_kl
from loopqwen.store import Store
from scripts.generalist_fit import STORE, RELEASE, BUDGET
from scripts.generalist_material import DATA, ROOT, OUT, lines
from scripts.middle_depth_budget import worker
from scripts.procedure_release import publish_delta

PACK = 128
DESIGN = ROOT / "distillation.json"


def positions(row):
    rng = random.Random("g2/" + row["prompt_hash"])
    n = len(row["a"])
    hard = sorted(rng.sample(range(n), min(n, 96)))
    teach = sorted(rng.sample(range(len(hard)), min(len(hard), 64)))
    # Include both visible and reasoning tokens when represented in the hard sample.
    if 248069 in row["a"] and len(teach) < len(hard):
        cut = row["a"].index(248069)
        for side in (False, True):
            eligible = [j for j, v in enumerate(hard) if (v > cut) == side]
            if eligible and not set(eligible).intersection(teach):
                teach[-1] = rng.choice(eligible)
                teach.sort()
    return hard, teach


def corpus():
    data = DATA / "distill.jsonl"
    if digest(data) != read(ROOT / "distill-data.json")["sha256"]:
        raise ValueError(data)
    return list(lines(data))


def teachers(until):
    data = corpus()
    if until % PACK or until > len(data):
        raise ValueError(until)
    design = digest(DESIGN)
    with worker("fit", f"soft-labels-{until}", root=OUT, budgets=BUDGET) as guard:
        frozen, tok = load_native(candidate=False)
        sibling, other = tutor(
            read(Path("research/experiments/projected-distillation-01.json"))
        )
        if tok.get_vocab() != other.get_vocab() or tok.encode("</think>") != [248069]:
            raise ValueError("effective vocabularies disagree")
        for offset in range(0, until, PACK):
            path = DATA / "soft" / f"{offset:05}.safetensors"
            meta = OUT / "soft" / f"{offset:05}.json"
            if meta.exists():
                old = read(meta)
                if digest(path) != old["sha256"] or old["design"] != design:
                    raise ValueError(path)
                continue
            start = time.monotonic()
            tensors = {}
            sample_n = 0
            for j, r in enumerate(data[offset : offset + PACK]):
                hpos, tpos = positions(r)
                indices = mx.array([len(r["p"]) - 1 + hpos[k] for k in tpos])
                sequence = mx.array([r["p"] + r["a"][:-1]])
                if r["teacher"] == "base":
                    states = frozen.model(sequence)[0, indices]
                    lg = project(frozen, states)
                else:
                    states = sibling.hidden(sequence)[0, indices]
                    lg = sibling.project(states)
                lg = lg.astype(mx.float32)
                top = mx.argpartition(-lg, 31, axis=-1)[:, :32]
                mass = mx.exp(
                    mx.take_along_axis(lg, top, axis=-1)
                    - mx.logsumexp(lg, axis=-1, keepdims=True)
                )
                tensors[f"{j}.ids"] = mx.contiguous(top.astype(mx.int32))
                tensors[f"{j}.mass"] = mx.contiguous(mass.astype(mx.float32))
                mx.eval(tensors[f"{j}.ids"], tensors[f"{j}.mass"])
                sample_n += len(tpos)
                guard()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.stem + ".tmp.safetensors")
            mx.save_safetensors(str(tmp), tensors)
            tmp.replace(path)
            save(
                meta,
                dict(
                    design=design,
                    data=read(ROOT / "distill-data.json")["sha256"],
                    sha256=digest(path),
                    offset=offset,
                    positions=sample_n,
                    bytes=path.stat().st_size,
                    seconds=time.monotonic() - start,
                ),
            )
            print("teacher", offset + PACK, sample_n, flush=True)


def objective(model, x, at, target, soft_at, ids, mass, weight):
    h = model.hidden(x)[0, at]
    lg = project(model.text, h).astype(mx.float32)
    hard = nn.losses.cross_entropy(lg, target).mean()
    kl = bucket_kl(lg[soft_at], ids, mass, 1.0)
    return hard + weight * kl


def fit(seed, until):
    data = corpus()
    if until % PACK or until > len(data):
        raise ValueError(until)
    parent = RELEASE / f"seed-{seed}-3072.safetensors"
    identity = dict(
        seed=seed,
        parent_sha=digest(parent),
        design=digest(DESIGN),
        data=read(ROOT / "distill-data.json")["sha256"],
        algorithm=digest(Path(__file__)),
        runtime=digest(Path("loopqwen/generalist.py")),
    )
    line = f"generalist/distilled-{seed}"
    store = Store(root=STORE)
    with worker("fit", f"distill-{seed}-{until}", root=OUT, budgets=BUDGET) as guard:
        model, _ = load_native(candidate=True, weights=parent, seed=seed)
        model.train()
        opt = optim.AdamW(
            learning_rate=optim.linear_schedule(4.5e-6, 4.5e-5, 48), weight_decay=0.01
        )
        opt.init(model.trainable_parameters())
        vg = nn.value_and_grad(model, objective)
        count = 0
        seconds = 0.0
        if store.get_ref("lineages/" + line + "/latest"):
            gen = store.generations(line)[0]
            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp) / "resume"
                store.materialize(gen["manifest"], d)
                old = read(d / "state.json")
                if old["identity"] != identity:
                    raise ValueError("incompatible distillation state")
                model.load_weights(str(d / "adapter.safetensors"), strict=False)
                opt.state = tree_unflatten(
                    list(mx.load(str(d / "optimizer.safetensors")).items())
                )
                count = old["examples"]
                seconds = old["seconds"]
                if int(opt.state["step"]) != count:
                    raise ValueError("optimizer cursor")
        for offset in range(count, until, PACK):
            path = DATA / "soft" / f"{offset:05}.safetensors"
            receipt = read(OUT / "soft" / f"{offset:05}.json")
            if (
                receipt["data"] != identity["data"]
                or receipt["design"] != identity["design"]
                or digest(path) != receipt["sha256"]
            ):
                raise ValueError(path)
            soft = mx.load(str(path))
            indices = list(range(PACK))
            if seed != 12031:
                random.Random(f"g2/{seed}/{offset}").shuffle(indices)
            records = []
            for j in indices:
                r = data[offset + j]
                hpos, tpos = positions(r)
                a = r["a"]
                p = r["p"]
                start = time.monotonic()
                val, g = vg(
                    model,
                    mx.array([p + a[:-1]]),
                    mx.array([len(p) - 1 + k for k in hpos]),
                    mx.array([a[k] for k in hpos]),
                    mx.array(tpos),
                    soft[f"{j}.ids"],
                    soft[f"{j}.mass"],
                    mx.array(1.2 if r["teacher"] == "base" else 0.35),
                )
                g, gn = optim.clip_grad_norm(g, 1.0)
                opt.update(model, g)
                mx.eval(val, gn, opt.state, model.trainable_parameters())
                dt = time.monotonic() - start
                seconds += dt
                count += 1
                if not all(math.isfinite(float(v)) for v in (val, gn)):
                    raise ValueError("nonfinite distillation")
                records.append(
                    dict(
                        row=offset + j,
                        family=r["family"],
                        positions=len(hpos),
                        teacher_positions=len(tpos),
                        loss=float(val),
                        seconds=dt,
                    )
                )
                guard()
            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                meta = dict(
                    identity=identity,
                    examples=count,
                    seconds=seconds,
                    gate=float(mx.tanh(model.gate)),
                )
                save(d / "state.json", meta)
                for k, v in (
                    ("adapter", model.trainable_parameters()),
                    ("optimizer", opt.state),
                ):
                    mx.save_safetensors(
                        str(d / (k + ".safetensors")), dict(tree_flatten(v))
                    )
                gen = store.publish_generation(
                    line, count, {p.name: p for p in d.iterdir()}, meta
                )
                if count in (1024, 4096, 8192):
                    publish_delta(
                        d / "adapter.safetensors",
                        RELEASE / f"distilled-{seed}-{count}.safetensors",
                        meta,
                        gen["manifest"],
                    )
                save(
                    OUT / "distill-fit" / f"{seed}-{count}.json",
                    dict(**meta, records=records, manifest=gen["manifest"]),
                )
            print("distilled", count, round(seconds, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("teacher", "fit"))
    p.add_argument("--until", required=True, type=int)
    p.add_argument("--seed", default=12031, type=int)
    a = p.parse_args()
    teachers(a.until) if a.stage == "teacher" else fit(a.seed, a.until)
