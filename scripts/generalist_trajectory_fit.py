"""Compare learning full intermediate trajectories with answer-only loss on identical contexts."""

import argparse
import math
import random
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from loopqwen.episodic import project
from loopqwen.generalist import load_native
from loopqwen.io import digest, read, save
from loopqwen.store import Store
from scripts.generalist_distill import PACK, positions
from scripts.generalist_distill import objective as retained_loss
from scripts.generalist_fit import BUDGET, RELEASE, STORE
from scripts.generalist_material import DATA, OUT, ROOT, lines
from scripts.middle_depth_budget import worker
from scripts.procedure_release import publish_delta


def positions_by_part(row):
    cut = row["boundary"]
    n = len(row["a"])
    if not 0 < cut < n - 1 or row["a"][cut] != 248069:
        raise ValueError("Missing or invalid thought boundary")
    rng = random.Random("trajectory/" + row["prompt_hash"])
    work = sorted(rng.sample(range(cut), min(64, cut)))
    inner = range(cut + 1, n - 1)
    final = [cut, *sorted(rng.sample(inner, min(62, len(inner)))), n - 1]
    return work, final


def trajectory_loss(model, x, select, labels, weights):
    hidden = model.hidden(x)[0, select]
    scores = project(model.text, hidden).astype(mx.float32)
    ce = nn.losses.cross_entropy(scores, labels)
    return mx.sum(ce * weights)


def revision_loss(model, x, start, labels, position, competing_token, coefficient):
    hidden = model.hidden(x)[0, start:]
    logits = project(model.text, hidden).astype(mx.float32)
    positive = nn.losses.cross_entropy(logits, labels).mean()
    gap = logits[position, labels[position]] - logits[position, competing_token]
    penalty = mx.logaddexp(mx.array(0.0), 1.0 - gap)
    return positive + coefficient * penalty, positive, gap


def fit(mode, seed, until):
    revision = mode in ("preserve", "contrast")
    kind = "verified-revision" if revision else "trajectory"
    dataset = DATA / (kind + ".jsonl")
    pin = read(ROOT / (kind + "-data.json"))
    horizons = (128, 512, 2048) if revision else (128, 512, 2048, 4096)
    if digest(dataset) != pin["sha256"] or until not in horizons:
        raise ValueError("Unknown corpus or horizon")
    if pin["rehearsal_source"] != read(ROOT / "distill-data.json")["sha256"]:
        raise ValueError("Prose rehearsal differs from the pinned teacher corpus")
    rows = list(lines(dataset))
    if until > len(rows):
        raise ValueError("Requested more training rows than enrolled")
    parent_name = f"preference-{seed}-2048" if revision else f"distilled-{seed}-4096"
    parent = RELEASE / (parent_name + ".safetensors")
    design = ROOT / ("verified-revision.md" if revision else "trajectory-study.md")
    if revision and (
        pin["design"] != digest(design)
        or not read(OUT / "seed-proposals.json")["training_eligible"]
    ):
        raise ValueError("Verified preference material failed its registered gate")
    identity = {
        "mode": mode,
        "seed": seed,
        "parent": digest(parent),
        "data": pin["sha256"],
        "method": digest(Path(__file__)),
        "design": digest(design),
        "runtime": digest(Path("loopqwen/generalist.py")),
    }
    tag = f"revision-{mode}-{seed}" if revision else f"trajectory-{mode}-{seed}"
    log_dir = OUT / ("revision-fit" if revision else "trajectory-fit")
    supervise_work = mode != "answer"
    lineage = "generalist/" + tag
    store = Store(root=STORE)
    if seed != 12031:
        for i in range(0, len(rows), PACK):
            group = rows[i : i + PACK]
            random.Random(f"trajectory/{seed}/{i}").shuffle(group)
            rows[i : i + PACK] = group
    group_budget = (
        ("generalist-verified-revision-first-fit", 3600)
        if revision and seed == 12031
        else None
    )
    with worker(
        "fit", f"{tag}-{until}", root=OUT, budgets=BUDGET, group_budget=group_budget
    ) as guard:
        model, _ = load_native(candidate=True, weights=parent, seed=seed)
        model.train()
        opt = optim.AdamW(
            learning_rate=optim.linear_schedule(3e-6, 3e-5, 64), weight_decay=0.01
        )
        opt.init(model.trainable_parameters())
        grad_turn = nn.value_and_grad(model, trajectory_loss)
        grad_prose = nn.value_and_grad(model, retained_loss)
        grad_revision = nn.value_and_grad(model, revision_loss) if revision else None
        step = 0
        seconds = 0.0
        if store.get_ref("lineages/" + lineage + "/latest"):
            generation = store.generations(lineage)[0]
            with tempfile.TemporaryDirectory() as scratch:
                d = Path(scratch) / "restore"
                store.materialize(generation["manifest"], d)
                state = read(d / "state.json")
                if state["identity"] != identity:
                    raise ValueError("Training identity differs")
                model.load_weights(str(d / "adapter.safetensors"), strict=False)
                opt.state = tree_unflatten(
                    list(mx.load(str(d / "optimizer.safetensors")).items())
                )
                step = state["updates"]
                seconds = state["seconds"]
                if int(opt.state["step"]) != step:
                    raise ValueError("Optimizer cursor differs")
                # Recover a publication interrupted after the atomic optimizer pointer moved.
                receipt = log_dir / f"{tag}-{step}.json"
                last_records = read(d / "records.json")
                restored = {
                    **state,
                    "manifest": generation["manifest"],
                    "records": last_records,
                }
                if receipt.exists() and read(receipt) != restored:
                    raise ValueError(
                        "Published fit receipt disagrees with its generation"
                    )
                if not receipt.exists():
                    save(receipt, restored)
                if step in (512, 2048, 4096):
                    target = RELEASE / f"{tag}-{step}.safetensors"
                    manifest = target.with_suffix(".json")
                    if not (target.is_file() and manifest.is_file()):
                        publish_delta(
                            d / "adapter.safetensors",
                            target,
                            state,
                            generation["manifest"],
                        )
                    if digest(target) != digest(d / "adapter.safetensors") or read(
                        manifest
                    )["sha256"] != digest(target):
                        raise ValueError("Serving delta differs from resumed optimizer")
        soft = {}
        for offset in range(step, until, PACK):
            observations = []
            for row in rows[offset : offset + PACK]:
                begin = time.monotonic()
                p, a = row["p"], row["a"]
                x = mx.array([p + a[:-1]])
                diagnostic = {}
                if "competing_token" in row:
                    if grad_revision is None:
                        raise ValueError(
                            "Unexpected competing answer in the trajectory corpus"
                        )
                    (loss, positive, gap), grad = grad_revision(
                        model,
                        x,
                        len(p) - 1,
                        mx.array(a),
                        row["difference_at"],
                        row["competing_token"],
                        0.25 if mode == "contrast" else 0.0,
                    )
                    mx.eval(positive, gap)
                    nw, nf = 0, len(a)
                    diagnostic = {
                        "proposal": row["proposal"],
                        "positive_ce": float(positive),
                        "correct_minus_wrong_logit": float(gap),
                    }
                elif row["boundary"] is None:
                    j = row["distill_index"]
                    start = j // PACK * PACK
                    if start not in soft:
                        path = DATA / "soft" / f"{start:05}.safetensors"
                        meta = read(OUT / "soft" / f"{start:05}.json")
                        if (
                            digest(path) != meta["sha256"]
                            or meta["data"] != pin["rehearsal_source"]
                        ):
                            raise ValueError(path)
                        soft[start] = mx.load(str(path))
                    bank = soft[start]
                    h, t = positions(row)
                    loss, grad = grad_prose(
                        model,
                        x,
                        mx.array([len(p) - 1 + i for i in h]),
                        mx.array([a[i] for i in h]),
                        mx.array(t),
                        bank[f"{j - start}.ids"],
                        bank[f"{j - start}.mass"],
                        mx.array(1.2),
                    )
                    nw, nf = 0, len(h)
                else:
                    work, final = positions_by_part(row)
                    nw, nf = len(work), len(final)
                    portion = 0.5 if supervise_work else 0.0
                    select = work + final
                    weights = mx.array(
                        [portion / nw] * nw + [(1.0 - portion) / nf] * nf,
                        dtype=mx.float32,
                    )
                    loss, grad = grad_turn(
                        model,
                        x,
                        mx.array([len(p) - 1 + i for i in select]),
                        mx.array([a[i] for i in select]),
                        weights,
                    )
                grad, norm = optim.clip_grad_norm(grad, 1)
                mx.eval(loss, norm, grad)
                if not math.isfinite(float(loss) + float(norm)):
                    raise ValueError("Nonfinite trajectory loss or gradient")
                opt.update(model, grad)
                mx.eval(model.trainable_parameters(), opt.state)
                dt = time.monotonic() - begin
                seconds += dt
                step += 1
                observations.append(
                    {
                        "hash": row["prompt_hash"],
                        "family": row["family"],
                        "work_projected": nw,
                        "work_supervised": nw if supervise_work else 0,
                        "answer_or_prose_supervised": nf,
                        "sequence": x.shape[1],
                        "loss": float(loss),
                        **diagnostic,
                        "gradient_norm": float(norm),
                        "seconds": dt,
                    }
                )
                guard()
            state = {
                "updates": step,
                "identity": identity,
                "seconds": seconds,
                "gate": float(mx.tanh(model.gate)),
            }
            with tempfile.TemporaryDirectory() as scratch:
                d = Path(scratch)
                save(d / "state.json", state)
                save(d / "records.json", observations)
                for name, params in (
                    ("adapter", model.trainable_parameters()),
                    ("optimizer", opt.state),
                ):
                    mx.save_safetensors(
                        str(d / (name + ".safetensors")), dict(tree_flatten(params))
                    )
                gen = store.publish_generation(
                    lineage, step, {f.name: f for f in d.iterdir()}, state
                )
                if step in (512, 2048, 4096):
                    publish_delta(
                        d / "adapter.safetensors",
                        RELEASE / f"{tag}-{step}.safetensors",
                        state,
                        gen["manifest"],
                    )
            save(
                log_dir / f"{tag}-{step}.json",
                {**state, "manifest": gen["manifest"], "records": observations},
            )
            print(tag, step, round(seconds, 2), flush=True)
    store.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("full", "answer", "preserve", "contrast"))
    p.add_argument("--seed", type=int, default=12031)
    p.add_argument("--until", type=int, required=True)
    fit(**vars(p.parse_args()))
