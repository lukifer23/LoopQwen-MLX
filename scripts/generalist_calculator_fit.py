"""Fit shared scalar and program readers on matched numeric and natural requests."""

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

from loopqwen.generalist import load_native
from loopqwen.io import digest, read, save
from loopqwen.store import Store
from scripts.generalist_calculator_data import DESIGN, PIN, TRAIN
from scripts.generalist_fit import BUDGET, RELEASE, STORE
from scripts.generalist_material import OUT, lines
from scripts.generalist_trajectory_fit import positions_by_part, trajectory_loss
from scripts.middle_depth_budget import worker
from scripts.procedure_release import publish_delta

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
    lineage = "generalist/" + tag
    log = OUT / "calculator-learning/fit"
    store = Store(root=STORE)

    def receipt(directory, manifest):
        state = read(directory / "state.json")
        records = read(directory / "records.json")
        if state["identity"] != ident or len(records) != PACK:
            raise ValueError("Checkpoint identity or pack mismatch")
        report = log / f"{tag}-{state['updates']}.json"
        value = {**state, "manifest": manifest, "records": records}
        if report.is_file() and read(report) != value:
            raise ValueError("Existing optimizer report differs")
        save(report, value)
        if state["updates"] == 2048:
            publish_delta(
                directory / "adapter.safetensors",
                RELEASE / f"{tag}-2048.safetensors",
                state,
                manifest,
            )

    try:
        with worker(
            "fit", f"{tag}-{until}", root=OUT, budgets=BUDGET, group_budget=FIT_BUDGET
        ) as guard:
            model, _ = load_native(candidate=True, weights=parent)
            model.train()
            opt = optim.AdamW(
                learning_rate=optim.linear_schedule(3e-6, 3e-5, 64), weight_decay=0.01
            )
            opt.init(model.trainable_parameters())
            grad_fn = nn.value_and_grad(model, trajectory_loss)
            step = 0
            seconds = 0.0
            if store.get_ref("lineages/" + lineage + "/latest"):
                generation = store.generations(lineage)[0]
                with tempfile.TemporaryDirectory() as tmp:
                    directory = Path(tmp) / "gen"
                    store.materialize(generation["manifest"], directory)
                    state = read(directory / "state.json")
                    if state["identity"] != ident:
                        raise ValueError("Different optimizer lineage")
                    model.load_weights(
                        str(directory / "adapter.safetensors"), strict=False
                    )
                    opt.state = tree_unflatten(
                        list(mx.load(str(directory / "optimizer.safetensors")).items())
                    )
                    step, seconds = state["updates"], state["seconds"]
                    if int(opt.state["step"]) != step or step != generation["step"]:
                        raise ValueError("Wrong optimizer cursor")
                    receipt(directory, generation["manifest"])
            for block in range(step, until, PACK):
                records = []
                for row in rows[block : block + PACK]:
                    guard()
                    a, positions, weights, work = targets(row, mode)
                    p = row["p"]
                    mx.synchronize()
                    begin = time.monotonic()
                    loss, grad = grad_fn(
                        model,
                        mx.array([p + a[:-1]]),
                        mx.array([len(p) - 1 + i for i in positions]),
                        mx.array([a[i] for i in positions]),
                        mx.array(weights, dtype=mx.float32),
                    )
                    grad, norm = optim.clip_grad_norm(grad, 1)
                    mx.eval(loss, norm, grad)
                    if not math.isfinite(float(loss) + float(norm)):
                        raise ValueError("Nonfinite calculation fit")
                    opt.update(model, grad)
                    mx.eval(model.trainable_parameters(), opt.state)
                    elapsed = time.monotonic() - begin
                    seconds += elapsed
                    step += 1
                    records.append(
                        {
                            "step": step,
                            "source": row["id"],
                            "edition": row.get("edition"),
                            "query": row.get("query"),
                            "family": row["family"],
                            "sequence": len(p) + len(a) - 1,
                            "work_targets": work,
                            "final_targets": len(positions) - work,
                            "loss": float(loss),
                            "gradient_norm": float(norm),
                            "seconds": elapsed,
                        }
                    )
                state = {
                    "updates": step,
                    "identity": ident,
                    "seconds": seconds,
                    "gate": float(mx.tanh(model.gate)),
                }
                with tempfile.TemporaryDirectory() as tmp:
                    directory = Path(tmp)
                    save(directory / "state.json", state)
                    save(directory / "records.json", records)
                    for name, tensors in (
                        ("adapter", model.trainable_parameters()),
                        ("optimizer", opt.state),
                    ):
                        mx.save_safetensors(
                            str(directory / (name + ".safetensors")),
                            dict(tree_flatten(tensors)),
                        )
                    gen = store.publish_generation(
                        lineage, step, {p.name: p for p in directory.iterdir()}, state
                    )
                    receipt(directory, gen["manifest"])
                print(tag, step, round(seconds, 2), flush=True)
    finally:
        store.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["program", "scalar"])
    cli.add_argument("--until", type=int, default=2048)
    fit(**vars(cli.parse_args()))
