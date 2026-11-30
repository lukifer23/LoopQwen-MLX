"""Fit the single registered v2.1 repair from the measured step-491 checkpoint.

The child starts from the pinned parent weights with a fresh optimizer, in its own
lineage, and trains on one to three transitions only. Ledger rows are supervised at
every exit: exits 1..T-1 decode the verifier's intermediate state through the
ordinary vocabulary head, and exit T decodes the required final answer. Routing,
power and ordinary rows rehearse the objectives that already work.

Publication is bounded: every eight updates plus each screen and stop boundary.
"""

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
from loopqwen.v21 import install
from loopqwen.v21_grading import grade
from scripts.loopqwen_v21_common import MODELS, REPORT, RUN, SEED, SPEC, charged
from scripts.loopqwen_v21_repair_diagnose import probe
from scripts.loopqwen_v21_worlds import save_gz

DATA = Path("research/sources/loopqwen-v21/repair")
OUT = REPORT / "repair"
LINEAGE = f"repair/seed{SEED}"
PARENT = "921e4d491c1f6f0d12e2100ee46f25fc38370e922364317cef7051a743750176"
MILESTONE = 120_000
CEILING = 250_000
SCREENS = (60_000, MILESTONE, CEILING)
PUBLISH_CADENCE = 8
BATCH = 8
SLOTS = ("ledger", "ledger", "ledger_pair", "routing", "routing", "power", "power")
LEDGER_GAIN = 0.10
FAMILY_LOSS = 0.05


def load_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def load_rows():
    rows = load_gz(DATA / "repair-train.json.gz")
    for row in rows:
        if row["transitions"] not in (1, 2, 3):
            raise ValueError("A four or six transition case entered the fitting set")
    return rows


def load_preservation(limit=220, cap=256):
    path = Path("research/sources/loopqwen-v2/rows.json.gz")
    rows = unpack(path)
    chosen = [
        row
        for row in rows
        if row.get("bucket") == "ordinary" and len(row["p"]) + len(row["y"]) <= cap
    ]
    random.Random(SEED).shuffle(chosen)
    return chosen[:limit]


def identity(rows, preservation):
    paths = [
        Path("loopqwen/v21.py"),
        Path("loopqwen/v21_grading.py"),
        Path("loopqwen/recurrence.py"),
        Path("loopqwen/kernels/gdn_backend.py"),
        Path(__file__),
    ]
    return {
        "base": digest(MODELS / "base" / "tool-export-files.json"),
        "data": digest(DATA / "repair-train.json.gz"),
        "order": digest(DATA / "manifest.json"),
        "spec": digest(SPEC),
        "seed": SEED,
        "passes": 3,
        "code": {str(path): digest(path) for path in paths},
        "parent": PARENT,
        "trainable": 2_359_297,
        "rows": len(rows),
        "preservation": len(preservation),
        "state_supervision": "ledger exits 1..T-1 through the ordinary head, weight 1.0",
    }


def order_for(rows, batches):
    """Deterministic per-batch composition with a recorded sequence hash."""
    buckets = {}
    for index, row in enumerate(rows):
        kind = "ledger_pair" if row.get("pair") else row["family"]
        buckets.setdefault(kind, []).append(index)
    for kind in buckets:
        if kind != "ledger_pair":
            random.Random(f"{SEED}:repair:{kind}").shuffle(buckets[kind])
    plan = []
    cursors = {kind: 0 for kind in buckets}
    epochs = {kind: 0 for kind in buckets}
    sequence = []
    for _ in range(batches):
        batch = []
        for kind in SLOTS:
            values = buckets.get(kind) or buckets["ledger"]
            position = cursors[kind]
            if position and position % len(values) == 0:
                epochs[kind] += 1
                random.Random(f"{SEED}:repair:{kind}:{epochs[kind]}").shuffle(values)
            batch.append(values[position % len(values)])
            cursors[kind] = position + 1
        sequence.append(batch)
    digest_value = hashlib.sha256(json.dumps(sequence).encode()).hexdigest()
    return sequence, digest_value


# ------------------------------------------------------------------ objective
def exit_loss(model, prompt_ids, target_ids, passes):
    ids = mx.array([list(prompt_ids) + list(target_ids[:-1])])
    start = len(prompt_ids) - 1
    _anchor, states = model.pass_states(ids, passes)
    logits = model.project(model.coda(states[-1])[:, start:])[0].astype(mx.float32)
    return nn.losses.cross_entropy(logits, mx.array(target_ids)).mean()


def preservation_loss(model, prompt_ids, answer_ids):
    values = [
        exit_loss(model, prompt_ids, answer_ids, passes) for passes in (1, 3)
    ]
    return mx.mean(mx.stack(values))


def accumulate(model, opt, state, rows, batch, preservation_row):
    """One update: per-exit forward/backward accumulation keeps the peak low."""
    accum = None
    values = []
    for index in batch:
        row = rows[index]
        jobs = [(row["answer_ids"], row["transitions"])]
        if row["family"] == "ledger" and row["state_target_ids"]:
            jobs += [
                (target, offset)
                for offset, target in enumerate(row["state_target_ids"], start=1)
            ]
        scale = 1.0 / (BATCH * len(jobs))
        for target, passes in jobs:
            value, grads = nn.value_and_grad(
                model, lambda m, p, t, k: exit_loss(m, p, t, k)
            )(model, row["prompt_ids"], target, passes)
            grads = tree_map(lambda g: g * scale, grads)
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
    if not all(math.isfinite(value) for value in values) or not 0 < magnitude < math.inf:
        raise FloatingPointError("Nonfinite repair update")
    return clipped, magnitude, values


# ---------------------------------------------------------------- persistence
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
    return store.publish_generation(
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
            reason="newest repair generation failed validation",
        )
    return resumed


def load_parent(store, model):
    work = RUN / "repair-parent"
    work.mkdir(parents=True, exist_ok=True)
    destination = work / ("pinned-" + PARENT[:16])
    if not destination.is_dir():
        store.materialize(PARENT, destination)
    weights = dict(mx.load(str(destination / "adapters.safetensors")))
    filtered = {name: value for name, value in weights.items() if not name.startswith("state_readout.")}
    expected = dict(tree_flatten(model.trainable_parameters()))
    if filtered.keys() != expected.keys():
        raise ValueError("Parent tensor inventory differs from the repaired decoder")
    for name, value in filtered.items():
        if value.shape != expected[name].shape or value.dtype != expected[name].dtype:
            raise ValueError("Parent tensor " + name + " differs in shape or dtype")
    model.load_weights(list(filtered.items()), strict=False)
    return {
        "manifest": PARENT,
        "directory": str(destination),
        "filtered": sorted(set(weights) - set(filtered)),
        "tensors": len(filtered),
    }


# --------------------------------------------------------------------- screen
def screen(model, tok, rows, passes=3):
    trace = probe(model, tok, rows, passes)
    summary = {}
    for family in ("routing", "ledger", "power"):
        subset = [row for row in trace if row["family"] == family and not row["missing"]]
        summary[family] = {
            "correct": sum(row["correct"] for row in subset),
            "complete": sum(row["complete"] for row in subset),
            "total": len(subset),
        }
    return summary, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap", type=float, default=3000.0)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    preservation = load_preservation()
    sequence, order_hash = order_for(rows, 400)
    ident = identity(rows, preservation)
    ident["order_rows"] = order_hash
    config = load_config()
    store = Store(config["root"], config)
    base, tok, _ = ordinary(MODELS / "base", require_release=True)
    model = install(base.text, passes=3, seed=SEED, readout=False)
    select(model, "native")
    model.checkpointing = True
    schedule_steps = math.ceil(CEILING / 1020)
    opt = optimizer(
        {
            "learning_rate": 3e-4,
            "weight_decay": 0.01,
            "warmup_fraction": 0.05,
            "steps": schedule_steps,
            "schedule": "cosine",
            "min_lr": 3e-5,
        }
    )
    state = {
        "step": 0,
        "positions": 0,
        "state_positions": 0,
        "cursor": 0,
        "next_rng_seed": SEED,
        "identity": ident,
        "log_cursor": 0,
        "phase": "train",
        "lineage": LINEAGE,
        "parent": PARENT,
        "optimizer_init": {
            "kind": "fresh_zero_moments",
            "schedule_steps": schedule_steps,
            "learning_rate": 3e-4,
            "warmup_fraction": 0.05,
            "min_lr": 3e-5,
            "weight_decay": 0.01,
        },
        "order": {"rows": order_hash, "slots": list(SLOTS), "batch": BATCH},
        "screens": {},
    }
    with charged("mechanism", "mechanism/fit-repair") as guard:
        guard(force=True)
        parent = load_parent(store, model)
        resumed = None
        if store.get_ref(f"lineages/{LINEAGE}/latest"):
            resumed = restore(store, model, opt, RUN / ("repair-restore-" + str(int(time.time()))))
            if resumed["result"].get("parent") != PARENT:
                raise SystemExit("The stored repair lineage descends from a different parent")
            state = {**state, **resumed["result"]}
            print("resumed", state["step"], state["positions"], flush=True)
        model.train()
        log_path = OUT / "fit-log.jsonl"
        started = time.monotonic()
        stop_reason = "ceiling"
        try:
            while True:
                guard(force=True)
                boundary = next(
                    (
                        target
                        for target in SCREENS
                        if state["positions"] >= target
                        and str(target) not in state["screens"]
                    ),
                    None,
                )
                if boundary is not None:
                    model.eval()
                    summary, trace = screen(model, tok, load_gz(DATA / "repair-dev.json.gz"))
                    save_gz(OUT / f"screen-{boundary}.json.gz", trace)
                    state["screens"][str(boundary)] = summary
                    save(OUT / f"screen-{boundary}.json", summary)
                    pin = f"repair-{boundary}"
                    published = persist(store, model, opt, state, RUN / "repair", pin=pin)
                    save(
                        OUT / f"screen-ref-{boundary}.json",
                        {
                            "manifest": published["manifest"],
                            "step": state["step"],
                            "positions": state["positions"],
                            "pin": "pins/" + pin,
                        },
                    )
                    print(
                        "screen", boundary, "gen", published["manifest"][:8],
                        json.dumps(summary), flush=True,
                    )
                    model.train()
                    if boundary == MILESTONE:
                        decision = advance(state["screens"], boundary)
                        state["advance"] = decision
                        save(OUT / "screen-decision.json", decision)
                        if not decision["advance"]:
                            stop_reason = "milestone_screen_missed"
                            break
                    if boundary == CEILING:
                        state["advance_ceiling"] = advance(state["screens"], boundary)
                        stop_reason = "ceiling"
                        break
                if state["positions"] >= CEILING:
                    stop_reason = "ceiling"
                    break
                batch = sequence[state["cursor"] % len(sequence)]
                preservation_row = preservation[state["step"] % len(preservation)]
                mx.random.seed(SEED + state["step"])
                tick = time.monotonic()
                clipped, magnitude, values = accumulate(
                    model, opt, state, rows, batch, preservation_row
                )
                guard(force=True)
                opt.update(model, clipped)
                mx.eval(model.trainable_parameters(), opt.state)
                state["step"] += 1
                state["cursor"] += 1
                state["positions"] += sum(
                    len(rows[index]["prompt_ids"]) + len(rows[index]["answer_ids"]) - 1
                    for index in batch
                ) + len(preservation_row["p"]) + len(preservation_row["y"]) - 1
                state["state_positions"] = state.get("state_positions", 0) + sum(
                    sum(len(item) for item in rows[index]["state_target_ids"]) - 1
                    for index in batch
                )
                state["next_rng_seed"] = SEED + state["step"]
                entry = {
                    "step": state["step"],
                    "positions": state["positions"],
                    "cursor": state["cursor"],
                    "loss": values,
                    "gradient_norm": magnitude,
                    "seconds": time.monotonic() - tick,
                    "peak": mx.get_peak_memory(),
                }
                with log_path.open("a") as stream:
                    stream.write(json.dumps(entry, sort_keys=True) + "\n")
                state["log_cursor"] = state["step"]
                state["log_sha"] = digest(log_path)
                if publish_due(
                    state["step"],
                    cadence=PUBLISH_CADENCE,
                    boundary=False,
                ):
                    published = persist(store, model, opt, state, RUN / "repair")
                    print(
                        "step", state["step"], "positions", state["positions"],
                        "loss", round(values[0], 3), "norm", round(magnitude, 2),
                        "s", round(entry["seconds"], 2), "gen", published["manifest"][:8],
                        flush=True,
                    )
                if time.monotonic() - started > args.cap:
                    stop_reason = "wall_cap"
                    break
        except InterruptedError as error:
            stop_reason = repr(error)
            print("stopped", stop_reason, flush=True)
        finally:
            model.eval()
            published = persist(store, model, opt, state, RUN / "repair")
            selected = select_child(state, published)
            store.set_ref("pins/repair-child", selected)
            receipt = {
                "stopped": stop_reason,
                "step": state["step"],
                "positions": state["positions"],
                "state_positions": state.get("state_positions", 0),
                "lineage": LINEAGE,
                "parent": PARENT,
                "parent_transfer": parent,
                "optimizer_init": state["optimizer_init"],
                "order": state["order"],
                "screens": state["screens"],
                "advance": state.get("advance"),
                "selected": selected,
                "generation": published["manifest"],
                "trainable": sum(v.size for _, v in tree_flatten(model.trainable_parameters())),
                "identity": ident,
                "seconds": time.monotonic() - started,
                "peak_bytes": mx.get_peak_memory(),
                "log": str(log_path),
                "log_sha": digest(log_path),
                "resumed_from": (resumed or {}).get("manifest"),
            }
            save(OUT / "fit.json", receipt)
            print(json.dumps({k: v for k, v in receipt.items() if k not in ("identity", "parent_transfer")}, indent=1))
            store.close()


def advance(screens, boundary):
    """The registered development signal, read on the fixed fresh panel."""
    parent = parent_scores()
    child = screens[str(boundary)]
    ledger = child["ledger"]["complete"] / child["ledger"]["total"]
    parent_ledger = parent["ledger"]["complete"] / parent["ledger"]["total"]
    loss = {
        family: (parent[family]["correct"] - child[family]["correct"])
        / parent[family]["total"]
        for family in ("routing", "power")
    }
    return {
        "boundary": boundary,
        "ledger_complete": ledger,
        "parent_ledger_complete": parent_ledger,
        "ledger_gain": ledger - parent_ledger,
        "family_loss": loss,
        "advance": bool(
            ledger - parent_ledger >= LEDGER_GAIN
            and all(value <= FAMILY_LOSS for value in loss.values())
        ),
        "rule": "ledger complete answers +10 points with at most 5 points lost on routing and power",
    }


def parent_scores():
    path = OUT / "diagnose.json"
    if not path.is_file():
        raise SystemExit("Run the diagnosis first: the developer panel parent scores are missing")
    receipt = read(path)
    summary = receipt["dev"]["3"]
    return {
        family: {
            "correct": summary["families"][family]["correct"],
            "complete": summary["families"][family]["complete"],
            "total": summary["families"][family]["total"],
        }
        for family in ("routing", "ledger", "power")
    }


def select_child(state, published):
    """The locked child: the screened checkpoint the registered rule selects."""
    milestone = read(OUT / f"screen-ref-{MILESTONE}.json") if (
        OUT / f"screen-ref-{MILESTONE}.json"
    ).is_file() else None
    ceiling = read(OUT / f"screen-ref-{CEILING}.json") if (
        OUT / f"screen-ref-{CEILING}.json"
    ).is_file() else None
    decision = state.get("advance") or {}
    if decision.get("advance") and ceiling is not None:
        return ceiling["manifest"]
    if milestone is not None:
        return milestone["manifest"]
    return published["manifest"]


if __name__ == "__main__":
    main()
