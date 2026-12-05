"""Qualify activation rematerialization and resume the original full-filing optimizer."""

import argparse
import math
import tempfile
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.models.qwen3_5 import DecoderLayer

from loopqwen.episodic import project
from loopqwen.generalist import load_native
from loopqwen.io import digest, read, save
from loopqwen.store import Store
from scripts.generalist_delivery_fit import positions
from scripts.generalist_filing_fit import FOLDER, PIN, SEED, TRAIN, fit
from scripts.generalist_fit import BUDGET, STORE
from scripts.generalist_material import OUT, ROOT, lines
from scripts.middle_depth_budget import worker
from scripts.procedure_release import publish_delta

DESIGN = ROOT / "filing-checkpointing.md"
QUAL = FOLDER / "checkpoint-qualification.json"
LINEAGE = "generalist/filing-narrative-37003"
THRESHOLD = 1200


@contextmanager
def rematerialize():
    original = DecoderLayer.__call__

    def checkpointed(layer, x, *args, **kwargs):
        if (
            not layer.training
            or x.shape[1] < THRESHOLD
            or kwargs.get("cache") is not None
        ):
            return original(layer, x, *args, **kwargs)

        # MLX transforms differentiate explicit inputs. Include every trainable
        # layer weight, as in the pinned mlx-lm trainer's grad_checkpoint.
        def apply(params, hidden):
            layer.update(params)
            return original(layer, hidden, *args, **kwargs)

        return mx.checkpoint(apply)(layer.trainable_parameters(), x)

    DecoderLayer.__call__ = checkpointed
    try:
        yield
    finally:
        DecoderLayer.__call__ = original


def identity():
    return {
        "design": digest(DESIGN),
        "implementation": digest(Path(__file__)),
        "enrollment": digest(PIN),
        "decoder": digest(
            Path(__import__(DecoderLayer.__module__, fromlist=["x"]).__file__)
        ),
        "threshold": THRESHOLD,
    }


def qualify():
    rows = list(lines(TRAIN))

    def length(r):
        return len(r.get("filing", r["compact"])) + len(r["a"]) - 1

    medium = next(r for r in rows if 1200 <= length(r) <= 1400)
    longest = max(rows, key=length)
    db = Store(root=STORE)
    try:
        generations = db.generations(LINEAGE)
        if [g["step"] for g in generations] != [192, 128]:
            raise ValueError("Unexpected interrupted generations")
        with (
            tempfile.TemporaryDirectory() as tmp,
            worker(
                "fit",
                "filing-rematerialization-qualification",
                root=OUT,
                budgets=BUDGET,
                group_budget=("generalist-filing-checkpoint-proof", 55),
            ) as guard,
        ):
            path = Path(tmp) / "state"
            db.materialize(generations[0]["manifest"], path)
            state = read(path / "state.json")
            if state["identity"]["enrollment"] != digest(PIN):
                raise ValueError("Different resumed data")
            verified_delta = Path(tmp) / "interrupted.safetensors"
            publish_delta(
                path / "adapter.safetensors",
                verified_delta,
                state,
                generations[0]["manifest"],
            )
            model, _ = load_native(candidate=True, weights=verified_delta, seed=SEED)
            model.train()

            def calculate(r, checkpoint):
                p = r.get("filing", r["compact"])
                pos = positions(r)
                x = mx.array([p + r["a"][:-1]])
                at = mx.array([len(p) - 1 + i for i in pos])
                gold = mx.array([r["a"][i] for i in pos])
                weights = mx.full((len(pos),), 1 / len(pos), dtype=mx.float32)

                def objective(net):
                    logits = project(net.text, net.hidden(x)[0, at]).astype(mx.float32)
                    loss = mx.sum(nn.losses.cross_entropy(logits, gold) * weights)
                    return loss, logits

                start = time.monotonic()
                with rematerialize() if checkpoint else nullcontext():
                    (loss, logits), grads = nn.value_and_grad(model, objective)(model)
                    mx.eval(loss, logits, grads)
                guard(force=True)
                return (
                    float(loss),
                    logits,
                    dict(tree_flatten(grads)),
                    time.monotonic() - start,
                )

            def difference(a, b):
                if a[2].keys() != b[2].keys():
                    raise ValueError("Different trainable tensors")
                sq = lambda x: mx.sum(mx.square(x.astype(mx.float32)))
                rel = mx.sqrt(
                    sum(sq(a[2][k] - b[2][k]) for k in a[2])
                    / sum(sq(v) for v in a[2].values())
                )
                return {
                    "loss": abs(a[0] - b[0]),
                    "logits_max": float(mx.max(mx.abs(a[1] - b[1]))),
                    "greedy_equal": bool(
                        mx.all(mx.argmax(a[1], axis=-1) == mx.argmax(b[1], axis=-1))
                    ),
                    "gradient_relative_l2": float(rel),
                    "gradient_tensors": len(a[2]),
                    "logits": list(a[1].shape),
                }

            a = calculate(medium, False)
            b = calculate(medium, False)
            ref = difference(a, b)
            base_seconds = [a[3], b[3]]
            del b
            c = calculate(medium, True)
            diff = difference(a, c)
            remat_seconds = c[3]
            del a, c
            bound = max(0.001, 4 * ref["gradient_relative_l2"])
            if not (
                diff["greedy_equal"]
                and diff["loss"] <= 0.01
                and diff["logits_max"] <= 0.01
                and diff["gradient_relative_l2"] <= bound
            ):
                raise ValueError(
                    f"Checkpoint qualification failed: {diff}, bound {bound}"
                )
            loss, logits, grads, elapsed = calculate(longest, True)
            if not math.isfinite(loss):
                raise ValueError("Nonfinite longest-row loss")
            save(
                QUAL,
                {
                    "identity": identity(),
                    "generation": generations[0]["manifest"],
                    "generations": generations,
                    "reference": ref,
                    "checkpointed": diff,
                    "gradient_bound": bound,
                    "medium_tokens": length(medium),
                    "medium_source": medium["source"],
                    "reference_seconds": base_seconds,
                    "checkpoint_seconds": remat_seconds,
                    "longest_tokens": length(longest),
                    "longest_loss": loss,
                    "longest_seconds": elapsed,
                    "peak_mlx": mx.get_peak_memory(),
                },
            )
    finally:
        db.close()


def resume():
    proof = read(QUAL)
    if proof["identity"] != identity():
        raise ValueError("Checkpoint qualification differs")
    db = Store(root=STORE)
    try:
        generation = db.generations(LINEAGE)[0]
    finally:
        db.close()
    if generation["step"] < 192 or (
        generation["step"] == 192 and generation["manifest"] != proof["generation"]
    ):
        raise ValueError("Unexpected resume boundary")
    record = FOLDER / "checkpoint-resume.json"
    state = (
        read(record)
        if record.exists()
        else {"qualification": digest(QUAL), "starts": []}
    )
    if state["qualification"] != digest(QUAL):
        raise ValueError("Changed proof during resumed fitting")
    state["starts"].append(generation)
    save(record, state)
    with rematerialize():
        fit("filing", 1024)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("qualify", "resume"))
    phase = p.parse_args().phase
    qualify() if phase == "qualify" else resume()
