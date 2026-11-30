"""M2: the resumable v3 fit driver and its validation.

``validate``  real mixed-length batch checks on Metal: loss versus an independent
              reference, padding invariance, and next-update-after-restore equality.
``run``       train to a pinned milestone (positions), checkpoint atomically, resume
              from the exact next batch with optimizer, cursor and data identity intact.

Identity guards: a resume refuses a checkpoint whose feature-cache tag, corpus digest,
seed, batch size, learning-rate settings or module size differ from the live run.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from loopqwen.io import read, save
from loopqwen.v3 import corpus, features, fit
from scripts.loopqwen_v3_common import REPORT, RUN, SEED, charged

CORPUS = RUN / "corpus"
FEATURES = RUN / "features"
FIT = RUN / "fit"
MILESTONES = (25_000, 100_000, 250_000)
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01
BATCH = 4
KEEP = 2


VARIANT = {"base": dict(lr=3e-4, batch=4, clip=None), "slot": dict(lr=1e-3, batch=8, clip=1.0)}
CONFIG = dict(variant="base")


def paths():
    v = CONFIG["variant"]
    suffix = "" if v == "base" else f"-{v}"
    return RUN / f"fit{suffix}", REPORT / f"fit{suffix}"


def setup(frozen=None):
    global FIT
    FIT = paths()[0]
    v = CONFIG["variant"]
    hp = VARIANT[v]
    frozen = frozen or features.Frozen()
    cache = features.Cache(FEATURES)
    train = read(CORPUS / "train.json")
    items = {row["id"]: row for row in train}
    engine = fit.Engine(frozen, cache, seed=SEED, learning_rate=hp["lr"],
                        weight_decay=WEIGHT_DECAY, variant=v, clip=hp["clip"])
    engine.prepare_preservation()
    curriculum = fit.Curriculum(cache, items, seed=SEED, batch_size=hp["batch"],
                                initial_fields=(v == "slot"))
    identity = {
        "feature_tag": cache.manifest["identity"]["tag"],
        "train_digest": cache.manifest["identity"]["train_digest"],
        "seed": SEED, "batch": hp["batch"], "learning_rate": hp["lr"], "variant": v, "clip": hp["clip"],
        "weight_decay": WEIGHT_DECAY, "parameters": engine.parameters,
        "cycle": len(curriculum.order),
    }
    return frozen, cache, engine, curriculum, identity


def digest_state(engine):
    flat = dict(tree_flatten(engine.module.trainable_parameters()))
    h = 0.0
    for name in sorted(flat):
        h += float(mx.sum(flat[name].astype(mx.float32) * (1 + (hash(name) % 7)))) 
    return h


def params(engine):
    return {k: np.array(v) for k, v in tree_flatten(engine.module.trainable_parameters())}


def max_diff(a, b):
    return max(float(np.max(np.abs(a[k] - b[k]))) for k in a)


def save_checkpoint(engine, curriculum, identity, root, extra=None):
    return engine.save(root, {
        "cursor": curriculum.cursor, "identity": identity, "milestone_state": extra or {},
    })


def prune(root, keep=KEEP):
    """Keep the newest ``keep`` complete generations; never touch the pointer's target."""
    root = Path(root)
    pointer = read(root / "latest.json")["directory"]
    generations = sorted(p for p in root.glob("step-*") if (p / "state.json").is_file())
    for old in generations[:-keep]:
        if old.name != pointer:
            shutil.rmtree(old)


def restore(engine, curriculum, identity, root):
    state = engine.restore(root)
    if state["identity"] != identity:
        diff = sorted(k for k in identity if identity[k] != state["identity"].get(k))
        raise RuntimeError(f"checkpoint identity does not match this run: {diff}")
    curriculum.cursor = state["cursor"]
    return state


# -------------------------------------------------------------------- validate
def validate(args):
    receipt = {"stage": "M2-validate"}
    with charged("mechanism", "v3/validate") as guard:
        frozen, cache, engine, curriculum, identity = setup()
        receipt["device"] = frozen.device
        assert mx.default_device() == mx.gpu
        # a real mixed-length batch from the live curriculum
        batch = None
        for cursor in range(len(curriculum.order) * 4):
            candidate = curriculum.at(cursor)
            if len(set(int(v) for v in candidate.lengths)) > 1:
                batch = candidate
                break
        receipt["batch"] = {
            "keys": batch.keys, "family": batch.family, "steps": batch.steps,
            "pre_steps": batch.pre_steps, "lengths": [int(v) for v in batch.lengths],
            "supervised_tokens": batch.supervised_tokens(), "positions": batch.positions(),
        }
        # move the bridge off zero so the endpoint is a real function of the slots
        for step in range(6):
            engine.train_step(curriculum.at(step))
        slots, _ = engine._episode(engine.module, batch)
        logits = engine.endpoint_logits(engine.module, batch, slots)
        mx.eval(logits)
        arr = np.array(logits.astype(mx.float32))
        labels = np.array(batch.labels)
        total, count = 0.0, 0
        for b, n in enumerate(batch.lengths):
            for t in range(int(n)):
                row = arr[b, t].astype("float64")
                m = row.max()
                total += float(m + np.log(np.exp(row - m).sum()) - row[labels[b, t]])
                count += 1
        reference = total / count
        live = float(fit.masked_cross_entropy(logits, batch.labels, batch.lengths))
        padded = arr.copy()
        for b, n in enumerate(batch.lengths):
            padded[b, int(n):] = 1e3
        perturbed = float(fit.masked_cross_entropy(mx.array(padded), batch.labels, batch.lengths))
        receipt["loss_contract"] = {
            "reference": reference, "live": live, "abs_diff": abs(reference - live),
            "padding_perturbed": perturbed, "padding_abs_diff": abs(perturbed - live),
            "supervised_tokens_counted": count,
            "supervised_tokens_expected": int(batch.lengths.sum()),
        }
        assert abs(reference - live) < 1e-4 and abs(perturbed - live) < 1e-4
        guard()

        # next update after restore equals the uninterrupted next update
        root = Path(args.scratch)
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)
        save_checkpoint(engine, curriculum, identity, root)
        a = curriculum.at(100)
        loss_a, parts_a = engine.train_step(a)
        after_a = params(engine)
        opt_a = {k: np.array(v) for k, v in tree_flatten(engine.optimizer.state)}

        frozen2, cache2, engine2, curriculum2, identity2 = setup(frozen)
        restore(engine2, curriculum2, identity2, root)
        b = curriculum2.at(100)
        loss_b, parts_b = engine2.train_step(b)
        after_b = params(engine2)
        opt_b = {k: np.array(v) for k, v in tree_flatten(engine2.optimizer.state)}
        receipt["restore_next_update"] = {
            "loss_uninterrupted": loss_a, "loss_restored": loss_b,
            "loss_equal": loss_a == loss_b,
            "param_max_abs_diff": max_diff(after_a, after_b),
            "optimizer_max_abs_diff": max(
                float(np.max(np.abs(opt_a[k].astype("float64") - opt_b[k].astype("float64"))))
                for k in opt_a),
            "step_after": [engine.step, engine2.step],
        }
        shutil.rmtree(root)
        receipt["peak_memory_gib"] = round(mx.get_peak_memory() / 2**30, 3)
    save(paths()[1] / "validate.json", receipt)
    print(json.dumps(receipt, indent=1))


# ------------------------------------------------------------------------- run
def run(args):
    receipt_path = paths()[1] / f"run-{args.to}.json"
    log_path = paths()[1] / "steps.jsonl"
    with charged("mechanism", f"v3/fit-to-{args.to}") as guard:
        frozen, cache, engine, curriculum, identity = setup()
        assert mx.default_device() == mx.gpu
        root = paths()[0] / "ckpt"
        resumed = None
        if (root / "latest.json").is_file():
            state = restore(engine, curriculum, identity, root)
            resumed = {"step": state["step"], "positions": state["positions"],
                       "cursor": state["cursor"]}
        else:
            root.mkdir(parents=True, exist_ok=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        started_positions, started = engine.positions, time.monotonic()
        rows, supervised = [], 0
        mx.reset_peak_memory()
        data_seconds = compute_seconds = 0.0
        last_ckpt = time.monotonic()
        while engine.positions < args.to:
            t0 = time.monotonic()
            batch = curriculum.next()
            t1 = time.monotonic()
            loss, parts = engine.train_step(batch)
            t2 = time.monotonic()
            data_seconds += t1 - t0
            compute_seconds += t2 - t1
            supervised += batch.supervised_tokens()
            row = {
                "step": engine.step, "positions": engine.positions, "cursor": curriculum.cursor,
                "bucket": f"{batch.family}/K{batch.steps}" + (f"/pre{batch.pre_steps}" if batch.pre_steps else ""),
                "loss": round(loss, 5), "endpoint": round(parts[0], 5),
                "fields": round(parts[1], 5), "preserve": round(parts[2], 7),
                "batch_positions": batch.positions(), "supervised": batch.supervised_tokens(),
                "data_s": round(t1 - t0, 4), "step_s": round(t2 - t1, 4),
            }
            rows.append(row)
            with log_path.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            engine.history.append([engine.step, round(loss, 5)])
            if engine.step % 25 == 0:
                guard()
            if time.monotonic() - last_ckpt > args.every:
                save_checkpoint(engine, curriculum, identity, root)
                prune(root)
                last_ckpt = time.monotonic()
        # pin the milestone before anything is evaluated
        pin = paths()[0] / "milestones" / f"pos-{args.to}"
        save_checkpoint(engine, curriculum, identity, root, {"milestone": args.to})
        latest = read(root / "latest.json")["directory"]
        if pin.exists():
            shutil.rmtree(pin)
        pin.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(root / latest, pin)
        prune(root)
        wall = time.monotonic() - started
        receipt = {
            "stage": "M2-run", "milestone": args.to, "device": str(mx.default_device()),
            "reached_positions": engine.positions, "steps": engine.step,
            "cursor": curriculum.cursor, "resumed": resumed, "identity": identity,
            "this_run": {
                "positions": engine.positions - started_positions,
                "supervised_tokens": supervised, "wall_seconds": round(wall, 2),
                "data_seconds": round(data_seconds, 2),
                "compute_seconds": round(compute_seconds, 2),
                "positions_per_second": round((engine.positions - started_positions) / wall, 1),
                "peak_memory_gib": round(mx.get_peak_memory() / 2**30, 3),
            },
            "loss_first": rows[0]["loss"] if rows else None,
            "loss_last_window": round(float(np.mean([r["endpoint"] for r in rows[-20:]])), 4) if rows else None,
            "pinned": str(pin),
            "disk_bytes": sum(f.stat().st_size for f in paths()[0].rglob("*") if f.is_file()),
        }
    save(receipt_path, receipt)
    print(json.dumps(receipt, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("base", "slot"), default="base")
    sub = parser.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--scratch", default=str(FIT / "validate-scratch"))
    r = sub.add_parser("run")
    r.add_argument("--to", type=int, required=True)
    r.add_argument("--every", type=float, default=30.0)
    args = parser.parse_args()
    CONFIG["variant"] = args.variant
    {"validate": validate, "run": run}[args.cmd](args)


if __name__ == "__main__":
    main()
