"""Fit the compact and full-working generalists on identical source orders."""

import argparse
import random
from pathlib import Path

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_delivery_fit import positions
from scripts.generalist_fit import RELEASE
from scripts.generalist_material import OUT, ROOT
from scripts.generalist_operand_data import FOLDER as PRIOR
from scripts.generalist_operand_data import ranked
from scripts.generalist_optimizer import train
from scripts.generalist_service_scale_data import PIN as DATA_PIN
from scripts.generalist_service_scale_data import TRAIN
from scripts.generalist_technical_rehearsal import prepare

FOLDER = OUT / "service-scale"
DESIGN = ROOT / "service-scale.md"
PIN = DESIGN.with_suffix(".json")
PARENT = "anchor-positive-12031-1024-q8"
SOURCE = RELEASE / (PARENT.removesuffix("-q8") + ".safetensors")
SEEDS = (91009, 102181)
MODES = ("compact", "full")
ARMS = tuple(f"scale-{m}-{s}-6144-q8" for s in SEEDS for m in MODES)
FIT = ("service-scale-fit", 6600)
EVAL = ("service-scale-eval", 1800)


def schedule(mode, seed):
    rr = read(TRAIN)
    random.Random(seed).shuffle(rr)
    for r in rr:
        full = r.pop("full_answer", None)
        if mode == "full" and full is not None:
            r["a"] = full
    return rr


def enroll():
    pub = read(DATA_PIN)
    if (
        digest(TRAIN) != pub["training"]
        or digest(SOURCE) != read(SOURCE.with_suffix(".json"))["sha256"]
    ):
        raise ValueError("Training inputs or parent differ")
    previous = sorted((PRIOR / "fit").glob("operand-hard-62213-*.json"))
    times = [r for p in previous for r in read(p)["records"]]
    if len(times) != 1536:
        raise ValueError("Incomplete timing reference")
    x = np.log2([[r["shifted"], r["targets"]] for r in times])
    time = np.array([r["seconds"] for r in times])
    forecast = {}
    orders = {}
    for m in MODES:
        seen = {}
        estimate = np.zeros(2)
        for r in schedule(m, SEEDS[0]):
            shape = (len(r["compact"]) + len(r["a"]) - 1, len(positions(r)))
            if shape not in seen:
                closest = np.argpartition(
                    np.sum((x - np.log2(shape)) ** 2, axis=1), 16
                )[:16]
                seen[shape] = np.quantile(time[closest], [0.5, 0.75])
            estimate += seen[shape]
        forecast[m] = estimate.tolist()
        for seed in SEEDS:
            rr = schedule(m, seed)
            orders[f"{m}/{seed}"] = ranked([ranked(r) for r in rr])
    save(
        PIN,
        {
            "design": digest(DESIGN),
            "builder": digest(Path("scripts/generalist_service_scale_fit.py")),
            "data": digest(DATA_PIN),
            "training": pub["training"],
            "parent": digest(SOURCE),
            "optimizer": digest(Path("scripts/generalist_optimizer.py")),
            "loss": digest(Path("scripts/generalist_technical_rehearsal.py")),
            "horizon": 6144,
            "orders": orders,
            "forecast_optimizer_seconds_median_p75_neighbors": forecast,
            "timing_reference": {str(p): digest(p) for p in previous},
            "fit_budget": FIT,
            "eval_budget": EVAL,
            "arms": ARMS,
        },
    )
    print(forecast, flush=True)


def fit(mode, seed, until):
    p = read(PIN)
    if any(
        (
            p["design"] != digest(DESIGN),
            p["builder"] != digest(Path("scripts/generalist_service_scale_fit.py")),
            p["training"] != digest(TRAIN),
            p["data"] != digest(DATA_PIN),
            p["parent"] != digest(SOURCE),
            p["optimizer"] != digest(Path("scripts/generalist_optimizer.py")),
            p["loss"] != digest(Path("scripts/generalist_technical_rehearsal.py")),
        )
    ):
        raise ValueError("Frozen scale study differs")
    primary = read(PRIOR / "primary.json")
    if any(primary["whole_model_pass"].values()):
        raise ValueError("Earlier study qualified for independent confirmation")
    rr = schedule(mode, seed)
    if ranked([ranked(r) for r in rr]) != p["orders"][f"{mode}/{seed}"]:
        raise ValueError("Changed source order")
    train(
        tag=f"scale-{mode}-{seed}",
        ident={
            "enrollment": digest(PIN),
            "seed": seed,
            "working": mode,
            "previous_primary": digest(PRIOR / "primary.json"),
        },
        parent=SOURCE,
        rows=rr,
        until=until,
        pack_size=64,
        releases=(6144,),
        log=FOLDER / "fit",
        group_budget=FIT,
        prepare=prepare,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("enroll", *MODES))
    cli.add_argument("--seed", choices=SEEDS, type=int, default=SEEDS[0])
    cli.add_argument("--until", type=int, default=6144)
    a = cli.parse_args()
    enroll() if a.mode == "enroll" else fit(a.mode, a.seed, a.until)
