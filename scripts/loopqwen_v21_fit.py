"""Fit the v2.1 recurrent mechanism from untouched Base through K3."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from loopqwen.evaluation.mechanism import unpack
from loopqwen.io import digest, read, save
from loopqwen.kernels.gdn_backend import select
from loopqwen.ordinary_model import ordinary
from loopqwen.store import Store, load_config, publish_due
from loopqwen.training.optimizers import optimizer
from loopqwen.v21 import READOUT_FIELDS, install
from loopqwen.v21_eval import quick_signal
from scripts.loopqwen_v21_common import MODELS, REPORT, RUN, SEED, SPEC, charged

DATA = Path("research/sources/loopqwen-v21/worlds")
OUT = REPORT / "mechanism"
LINEAGE = f"mechanism/seed{SEED}"
MILESTONE_POSITIONS = 500_000
ANNEAL_START = 350_000
EXPAND_POSITIONS = 1_000_000
BATCH = 8
STEPS = 1200
PUBLISH_CADENCE = 16


def load_worlds():
    with gzip.open(DATA / "train.json.gz", "rt", encoding="utf-8") as stream:
        rows = json.load(stream)
    for row in rows:
        row["state_targets"] = [
            (item["pass"], name, value)
            for item in row["state_labels"]
            for name, value in item["values"].items()
        ]
    return rows


def load_preservation(limit=220, cap=256):
    path = Path("research/sources/loopqwen-v2/rows.json.gz")
    if not path.is_file():
        return []
    rows = unpack(path)
    chosen = [
        row
        for row in rows
        if row.get("bucket") == "ordinary" and len(row["p"]) + len(row["y"]) <= cap
    ]
    random.Random(SEED).shuffle(chosen)
    return chosen[:limit]


def identity(worlds, preservation):
    paths = [
        Path("loopqwen/v21.py"),
        Path("loopqwen/recurrence.py"),
        Path("loopqwen/kernels/gdn_backend.py"),
        Path(__file__),
    ]
    return {
        "base": digest(MODELS / "base" / "tool-export-files.json"),
        "data": digest(DATA / "train.json.gz"),
        "order": digest(DATA / "manifest.json"),
        "spec": digest(SPEC),
        "seed": SEED,
        "passes": 3,
        "code": {str(path): digest(path) for path in paths},
        "trainable": 2_916_897,
        "worlds": len(worlds),
        "preservation": len(preservation),
    }


def world_batches(worlds):
    buckets = {}
    for index, row in enumerate(worlds):
        buckets.setdefault((row["family"], row["transitions"]), []).append(index)
    keys = sorted(buckets)
    for key in keys:
        random.Random(f"{SEED}:{key}").shuffle(buckets[key])
    order = []
    cursors = {key: 0 for key in keys}
    total = len(worlds)
    while len(order) < total:
        for key in keys:
            values = buckets[key]
            if not values:
                continue
            order.append(values[cursors[key] % len(values)])
            cursors[key] += 1
    rng = random.Random(SEED + 17)
    rng.shuffle(order)
    return order


def field_losses(logits, targets):
    losses = []
    offset = 0
    for name, width in READOUT_FIELDS:
        match = next((value for field, value in targets if field == name), None)
        if match is not None:
            losses.append(
                nn.losses.cross_entropy(
                    logits[:, offset : offset + width], mx.array([match])
                )
            )
        offset += width
    return losses


def world_loss(model, prompt_ids, answer_ids, state_targets, transitions, state_weight):
    ids = mx.array([prompt_ids + answer_ids[:-1]])
    start = len(prompt_ids) - 1
    _anchor, states = model.pass_states(ids, transitions)
    logits = model.project(model.coda(states[-1])[:, start:])[0].astype(mx.float32)
    loss = nn.losses.cross_entropy(logits, mx.array(answer_ids)).mean()
    if state_weight > 0 and transitions > 1:
        grouped = {}
        for physical, name, value in state_targets:
            grouped.setdefault(physical, []).append((name, value))
        for physical, targets in grouped.items():
            hidden = states[physical - 1][:, start]
            readout = model.state_readout(hidden)
            parts = field_losses(readout, targets)
            if parts:
                loss = loss + state_weight * mx.mean(mx.stack(parts))
    return loss


def preservation_loss(model, prompt_ids, answer_ids):
    ids = mx.array([prompt_ids + answer_ids[:-1]])
    start = len(prompt_ids) - 1
    values = []
    for passes in (1, 3):
        _anchor, states = model.pass_states(ids, passes)
        logits = model.project(model.coda(states[-1])[:, start:])[0].astype(mx.float32)
        values.append(nn.losses.cross_entropy(logits, mx.array(answer_ids)).mean())
    return mx.mean(mx.stack(values))


def state_weight(positions):
    if positions <= ANNEAL_START:
        return 1.0
    if positions >= MILESTONE_POSITIONS:
        return 0.0
    fraction = (positions - ANNEAL_START) / (MILESTONE_POSITIONS - ANNEAL_START)
    return max(0.0, 1.0 - fraction)


def build_optimizer():
    return optimizer(
        {
            "learning_rate": 3e-4,
            "weight_decay": 0.01,
            "warmup_fraction": 0.05,
            "steps": STEPS,
            "schedule": "cosine",
            "min_lr": 3e-5,
        }
    )


def persist(store, model, opt, state, folder, pin=None):
    folder.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(
        str(folder / "adapters.safetensors"),
        dict(tree_flatten(model.trainable_parameters())),
    )
    mx.save_safetensors(str(folder / "optimizer.safetensors"), dict(tree_flatten(opt.state)))
    state = dict(state)
    state["hashes"] = {
        name: digest(folder / name)
        for name in ("adapters.safetensors", "optimizer.safetensors")
    }
    save(folder / "state.json", state)
    published = store.publish_generation(
        LINEAGE,
        state["step"],
        {
            name: folder / name
            for name in ("adapters.safetensors", "optimizer.safetensors", "state.json")
        },
        state,
        keep=2,
        pin=pin,
    )
    return published


def restore(store, model, opt, folder):
    def validate(directory):
        state = json.loads((directory / "state.json").read_text())
        if any(digest(directory / name) != sha for name, sha in state["hashes"].items()):
            raise ValueError("damaged generation")
        weights = mx.load(str(directory / "adapters.safetensors"))
        expected = dict(tree_flatten(model.trainable_parameters()))
        if weights.keys() != expected.keys():
            raise ValueError("tensor inventory differs")
        model.load_weights(list(weights.items()), strict=False)
        opt.state = tree_unflatten(
            list(mx.load(str(directory / "optimizer.safetensors")).items())
        )
        return state

    folder.mkdir(parents=True, exist_ok=True)
    resumed = store.resume_generation(LINEAGE, validate, folder)
    if resumed["rolled_back"]:
        store.record_rollback(
            LINEAGE,
            resumed["history"][0]["manifest"],
            resumed["manifest"],
            reason="newest generation failed validation",
        )
    return resumed


def train(guard, *, fresh=False):
    OUT.mkdir(parents=True, exist_ok=True)
    worlds = load_worlds()
    preservation = load_preservation()
    if not preservation:
        raise ValueError("Preservation rows are required")
    order = world_batches(worlds)
    order_id = hashlib.sha256(json.dumps(order).encode()).hexdigest()
    ident = identity(worlds, preservation)
    ident["order_rows"] = order_id
    config = load_config()
    store = Store(config["root"], config)

    base, tok, _ = ordinary(MODELS / "base", require_release=True)
    model = install(base.text, passes=3, seed=SEED)
    select(model, "native")
    model.checkpointing = True
    opt = build_optimizer()
    state = {
        "step": 0,
        "positions": 0,
        "cursor": 0,
        "epoch": 0,
        "next_rng_seed": SEED,
        "identity": ident,
        "log_cursor": 0,
        "phase": "train",
    }
    if not fresh and store.get_ref(f"lineages/{LINEAGE}/latest"):
        resumed = restore(
            store, model, opt, RUN / ("mechanism-restore-" + str(int(time.time())))
        )
        state = {**state, **resumed["result"]}
        state["resumed_from"] = resumed["manifest"]
        state["rolled_back"] = resumed["rolled_back"]
        print("resumed", state["step"], state["positions"], flush=True)

    log_path = OUT / "train-log.jsonl"
    log_cursor = state.get("log_cursor", 0)
    if log_path.is_file() and log_cursor == 0:
        log_cursor = sum(1 for _ in log_path.open())
    model.train()
    started = time.monotonic()
    stop_reason = "target"
    signal = read(OUT / "early-signal.json") if (OUT / "early-signal.json").is_file() else None
    try:
        while True:
            guard(force=True)
            if signal is None and state["positions"] >= MILESTONE_POSITIONS:
                model.eval()
                signal = quick_signal(model, tok, load_dev())
                save(OUT / "early-signal.json", signal)
                model.train()
                if not signal["monotone"]:
                    stop_reason = "early_signal_missed"
                    break
                state["expanded"] = True
            if state["positions"] >= (
                EXPAND_POSITIONS if state.get("expanded") else MILESTONE_POSITIONS
            ):
                break
            if state.get("anneal_signal") is None and state["positions"] >= ANNEAL_START:
                model.eval()
                anneal = quick_signal(model, tok, load_dev())
                save(OUT / "anneal-signal.json", anneal)
                model.train()
                state["anneal_signal"] = anneal["monotone"]
            batch_indices = [
                order[(state["cursor"] + offset) % len(order)] for offset in range(BATCH - 1)
            ]
            preservation_row = preservation[state["step"] % len(preservation)]
            mx.random.seed(SEED + state["step"])
            tick = time.monotonic()
            accum = None
            values = []
            weight = state_weight(state["positions"])
            for index in batch_indices:
                row = worlds[index]
                value, grads = nn.value_and_grad(
                    model,
                    lambda m, p, a, s, t, w: world_loss(m, p, a, s, t, w),
                )(
                    model,
                    row["prompt_ids"],
                    row["answer_ids"],
                    row["state_targets"],
                    row["transitions"],
                    weight,
                )
                grads = tree_map(lambda g: g / BATCH, grads)
                accum = grads if accum is None else tree_map(lambda a, b: a + b, accum, grads)
                mx.eval(value, accum)
                values.append(float(value.item()))
            value, grads = nn.value_and_grad(model, preservation_loss)(
                model, preservation_row["p"], preservation_row["y"]
            )
            grads = tree_map(lambda g: g / BATCH, grads)
            accum = tree_map(lambda a, b: a + b, accum, grads)
            mx.eval(value, accum)
            values.append(float(value.item()))
            clipped, norm = optim.clip_grad_norm(accum, 1.0)
            magnitude = float(norm.item())
            if not all(math.isfinite(v) for v in values) or not 0 < magnitude < math.inf:
                raise FloatingPointError("Nonfinite mechanism update")
            guard(force=True)
            opt.update(model, clipped)
            mx.eval(model.trainable_parameters(), opt.state)
            state["step"] += 1
            state["cursor"] += BATCH - 1
            state["positions"] += sum(
                len(worlds[index]["prompt_ids"]) + len(worlds[index]["answer_ids"]) - 1
                for index in batch_indices
            ) + len(preservation_row["p"]) + len(preservation_row["y"]) - 1
            state["next_rng_seed"] = SEED + state["step"]
            entry = {
                "step": state["step"],
                "positions": state["positions"],
                "cursor": state["cursor"],
                "state_weight": weight,
                "loss": values,
                "gradient_norm": magnitude,
                "seconds": time.monotonic() - tick,
                "peak": mx.get_peak_memory(),
            }
            with log_path.open("a") as stream:
                stream.write(json.dumps(entry, sort_keys=True) + "\n")
            log_cursor += 1
            state["log_cursor"] = log_cursor
            state["log_sha"] = digest(log_path)
            if publish_due(
                state["step"],
                cadence=PUBLISH_CADENCE,
                boundary=state["positions"] >= MILESTONE_POSITIONS
                and not state.get("pinned"),
            ):
                pin = (
                    "mechanism-0.5m"
                    if state["positions"] >= MILESTONE_POSITIONS and not state.get("pinned")
                    else None
                )
                if pin:
                    state["pinned"] = True
                published = persist(store, model, opt, state, RUN / "mechanism", pin=pin)
                print(
                    "step",
                    state["step"],
                    "positions",
                    state["positions"],
                    "loss",
                    round(values[-1], 3),
                    "norm",
                    round(magnitude, 2),
                    "s",
                    round(entry["seconds"], 2),
                    "gen",
                    published["manifest"][:8],
                    flush=True,
                )
            if state["step"] >= STEPS:
                stop_reason = "schedule_end"
                break
    except InterruptedError as error:
        stop_reason = repr(error)
        print("stopped", stop_reason, flush=True)
    finally:
        model.eval()
        published = persist(store, model, opt, state, RUN / "mechanism")
        receipt = {
            "stopped": stop_reason,
            "step": state["step"],
            "positions": state["positions"],
            "worlds": len(worlds),
            "preservation": len(preservation),
            "trainable": sum(v.size for _, v in tree_flatten(model.trainable_parameters())),
            "generation": published["manifest"],
            "identity": ident,
            "early_signal": signal,
            "anneal_signal": state.get("anneal_signal"),
            "seconds": time.monotonic() - started,
            "peak_bytes": mx.get_peak_memory(),
            "log": str(log_path),
            "log_sha": digest(log_path),
            "log_cursor": log_cursor,
        }
        save(OUT / "fit.json", receipt)
        store.close()
        print(json.dumps({k: v for k, v in receipt.items() if k != "identity"}, indent=1))


def load_dev():
    with gzip.open(DATA / "dev.json.gz", "rt", encoding="utf-8") as stream:
        return json.load(stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    with charged("mechanism", "mechanism/fit") as guard:
        train(guard, fresh=args.fresh)
