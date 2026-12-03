"""Run and resume shared generalist objectives on one native worker."""

import math
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from loopqwen.generalist import load_native
from loopqwen.io import digest, read, save
from loopqwen.store import Store
from scripts.generalist_fit import BUDGET, RELEASE, STORE
from scripts.generalist_material import OUT
from scripts.middle_depth_budget import worker
from scripts.procedure_release import publish_delta


def train(
    *,
    tag,
    ident,
    parent,
    rows,
    until,
    pack_size,
    releases,
    log,
    group_budget,
    prepare,
    verify_first=None,
):
    if until < pack_size or until > len(rows) or until % pack_size:
        raise ValueError("Incomplete or unaligned training exposure")
    ident = {**ident, "optimizer_worker": digest(Path(__file__))}
    lineage = "generalist/" + tag
    store = Store(root=STORE)

    def receipt(directory, manifest):
        state = read(directory / "state.json")
        records = read(directory / "records.json")
        if state["identity"] != ident or len(records) != pack_size:
            raise ValueError("Checkpoint identity or pack mismatch")
        report = log / f"{tag}-{state['updates']}.json"
        value = {**state, "manifest": manifest, "records": records}
        if report.is_file() and read(report) != value:
            raise ValueError("Existing optimizer report differs")
        save(report, value)
        if state["updates"] in releases:
            publish_delta(
                directory / "adapter.safetensors",
                RELEASE / f"{tag}-{state['updates']}.safetensors",
                state,
                manifest,
            )

    try:
        with worker(
            "fit", f"{tag}-{until}", root=OUT, budgets=BUDGET, group_budget=group_budget
        ) as guard:
            model, _ = load_native(candidate=True, weights=parent, seed=ident["seed"])
            model.train()
            opt = optim.AdamW(
                learning_rate=optim.linear_schedule(3e-6, 3e-5, 64), weight_decay=0.01
            )
            opt.init(model.trainable_parameters())
            compute = prepare(model)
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
            for block in range(step, until, pack_size):
                records = []
                for row in rows[block : block + pack_size]:
                    guard()
                    mx.synchronize()
                    begin = time.monotonic()
                    loss, grad, metadata = compute(row)
                    grad, norm = optim.clip_grad_norm(grad, 1)
                    mx.eval(loss, norm, grad)
                    if not math.isfinite(float(loss) + float(norm)):
                        raise ValueError(f"Nonfinite update in {tag}")
                    if step == 0 and verify_first is not None:
                        verify_first(metadata, float(loss), float(norm))
                    opt.update(model, grad)
                    mx.eval(model.trainable_parameters(), opt.state)
                    elapsed = time.monotonic() - begin
                    seconds += elapsed
                    step += 1
                    records.append(
                        {
                            "step": step,
                            **metadata,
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
