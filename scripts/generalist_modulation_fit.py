"""Fit native eight-bit recurrent readers in the frozen parent's rank bases."""

import argparse
import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from loopqwen.io import digest, read, save
from loopqwen.rank_modulation import build
from loopqwen.store import Store
from scripts.generalist_fit import RELEASE, STORE
from scripts.generalist_operand_data import ranked
from scripts.generalist_service_scale_fit import OUT, ROOT, SOURCE, TRAIN, schedule
from scripts.generalist_technical_rehearsal import prepare
from scripts.middle_depth_budget import worker
from scripts.procedure_release import publish_delta

DEST = OUT / "rank-modulation"
DESIGN = ROOT / "rank-modulation.md"
PIN = DESIGN.with_suffix(".json")
SEEDS = (119419, 130003)
MODES = ("static", "conditional")
ARMS = tuple(f"modulation-{m}-{s}-6144-q8" for s in SEEDS for m in MODES)
DIAGONAL = tuple(
    a + "-diagonal" for a in ARMS if a.startswith("modulation-conditional-")
)
LIMITS = {"fit": 8400, "eval": 2100, "profile": 120}


def evaluation(arm, split, protocol, width=8):
    pairs = {
        ("development", "thinking-long"),
        ("calculator-exhibits", "thinking"),
        ("calculator-tatqa", "thinking"),
        ("retention", "likelihood"),
    }
    if (
        width != 8
        or (split, protocol) not in pairs
        or read(PIN)["files"][str(DESIGN)] != digest(DESIGN)
    ):
        raise ValueError("Unexpected rank-modulation evaluation")
    if arm in DIAGONAL:
        if (split, protocol) != ("development", "thinking-long") or not all(
            (DEST / (a + ".json")).is_file() for a in ARMS
        ):
            raise ValueError(
                "The diagonal intervention requires four complete primary comparisons"
            )
    elif arm not in ARMS:
        raise ValueError("Unknown rank-modulated release")
    return DEST, LIMITS, ("modulation-eval", LIMITS["eval"])


def enroll():
    if list((DEST / "fit").glob("*.json")):
        raise ValueError("Fitting has started")
    sources = [
        DESIGN,
        TRAIN,
        SOURCE,
        Path(__file__),
        Path("loopqwen/rank_modulation.py"),
        Path("scripts/generalist_technical_rehearsal.py"),
        Path("scripts/generalist_trajectory_fit.py"),
        Path("scripts/generalist_delivery_fit.py"),
    ]
    save(
        PIN,
        {
            "files": {str(p): digest(p) for p in sources},
            "orders": {
                str(s): ranked([ranked(r) for r in schedule("full", s)]) for s in SEEDS
            },
            "precision": "int8/g64",
            "trainable": 16896,
            "budgets": LIMITS,
            "arms": ARMS,
        },
    )


def inputs(seed):
    pin = read(PIN)
    if any(digest(Path(k)) != v for k, v in pin["files"].items()):
        raise ValueError("Frozen training material changed")
    rows = schedule("full", seed)
    if (
        ranked([ranked(r) for r in rows]) != pin["orders"][str(seed)]
        or len(rows) != 6144
    ):
        raise ValueError("Training order differs")
    return rows


def fit(mode, seed, until):
    rows = inputs(seed)
    proof = read(DEST / "qualification.json")
    if not proof["passed"] or proof["registration"] != digest(PIN):
        raise ValueError("Native qualification is incomplete")
    tag = f"modulation-{mode}-{seed}"
    identity = {
        "enrollment": digest(PIN),
        "seed": seed,
        "modulation": mode,
        "qualification": digest(DEST / "qualification.json"),
    }
    portable = {
        "parameterization": "rank-modulation-v1",
        "modulation": mode,
        "parent_file": SOURCE.name,
        "parent_sha256": digest(SOURCE),
    }
    lineage = "generalist/" + tag
    log = DEST / "fit"

    def record(folder, manifest):
        state = read(folder / "state.json")
        batch = read(folder / "records.json")
        if (
            state["identity"] != identity
            or len(batch) != 64
            or batch[-1]["step"] != state["updates"]
        ):
            raise ValueError("Mismatched optimizer pack")
        file = log / (tag + f"-{state['updates']}.json")
        value = {**state, "manifest": manifest, "records": batch}
        if file.exists() and read(file) != value:
            raise ValueError("Training receipt conflicts with restored generation")
        save(file, value)
        if state["updates"] == 6144:
            publish_delta(
                folder / "adapter.safetensors",
                RELEASE / (tag + "-6144.safetensors"),
                {**state, **portable},
                manifest,
            )
        return state

    with worker(
        "fit",
        tag + f"-{until}",
        root=DEST,
        budgets=LIMITS,
        group_budget=(tag + "-fit", 2100),
    ) as guard:
        model, _ = build(SOURCE, mode)
        model.train()
        opt = optim.AdamW(
            learning_rate=optim.linear_schedule(1e-4, 1e-3, 64), weight_decay=0.01
        )
        opt.init(model.trainable_parameters())
        compute = prepare(model)
        db = Store(root=STORE)
        try:
            step = 0
            seconds = 0.0
            resumed = None
            gens = db.generations(lineage)
            if gens:
                resumed = gens[0]["manifest"]
                with TemporaryDirectory() as tmp:
                    folder = Path(tmp) / "restored"
                    db.materialize(resumed, folder)
                    state = record(folder, resumed)
                    model.load_weights(
                        str(folder / "adapter.safetensors"), strict=False
                    )
                    opt.state = tree_unflatten(
                        list(mx.load(str(folder / "optimizer.safetensors")).items())
                    )
                    step, seconds = state["updates"], state["seconds"]
                    if int(opt.step) != step or gens[0]["step"] != step:
                        raise ValueError("Restored optimizer cursor differs")
            while step < until:
                batch = []
                for row in rows[step : step + 64]:
                    guard()
                    mx.synchronize()
                    start = time.monotonic()
                    loss, grad, seen = compute(row)
                    grad, norm = optim.clip_grad_norm(grad, 1)
                    mx.eval(loss, norm, grad)
                    if not math.isfinite(float(loss) + float(norm)):
                        raise ValueError("Nonfinite rank modulation update")
                    opt.update(model, grad)
                    mx.eval(model.trainable_parameters(), opt.state)
                    wall = time.monotonic() - start
                    seconds += wall
                    step += 1
                    batch.append(
                        {
                            "step": step,
                            **seen,
                            "loss": float(loss),
                            "gradient_norm": float(norm),
                            "seconds": wall,
                        }
                    )
                state = {
                    "identity": identity,
                    "updates": step,
                    "seconds": seconds,
                    "resumed": resumed,
                }
                with TemporaryDirectory() as tmp:
                    folder = Path(tmp)
                    save(folder / "state.json", state)
                    save(folder / "records.json", batch)
                    mx.save_safetensors(
                        str(folder / "adapter.safetensors"),
                        dict(tree_flatten(model.trainable_parameters())),
                    )
                    mx.save_safetensors(
                        str(folder / "optimizer.safetensors"),
                        dict(tree_flatten(opt.state)),
                    )
                    gen = db.publish_generation(
                        lineage, step, {p.name: p for p in folder.iterdir()}, state
                    )
                    record(folder, gen["manifest"])
                print(tag, step, round(seconds, 2), flush=True)
        finally:
            db.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("enroll", *MODES))
    cli.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    cli.add_argument("--until", type=int, choices=(64, 6144), default=6144)
    a = cli.parse_args()
    enroll() if a.mode == "enroll" else fit(a.mode, a.seed, a.until)
