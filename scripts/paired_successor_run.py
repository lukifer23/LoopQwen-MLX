"""Interleave the two A12 fits at comparable recoverable horizons."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from loopqwen.store import Store
import time
from statistics import median
from loopqwen.io import read, save
from scripts.native_healthy import healthy
from scripts.paired_successor_data import OUT, STORE


def horizon(arm):
    files = sorted((OUT / "train" / arm).glob("*.json"))
    return read(files[-1])["lifetime_updates"] if files else 0


def preserve_common():
    step = horizon("mixed")
    if not step or step != horizon("twin"):
        return
    store = Store(root=STORE)
    name = "a12/matched-adapters"
    generations = store.generations(name)
    if generations and generations[0]["step"] == step:
        return
    started = time.monotonic()
    files = {}
    info = {}
    with tempfile.TemporaryDirectory(dir=STORE.parent) as temp:
        for arm in ("mixed", "twin"):
            folder = Path(temp) / arm
            generation = store.generations("a12/" + arm)[0]
            assert generation["step"] == step
            store.materialize(generation["manifest"], folder)
            state = read(folder / "state.json")
            files[arm + ".safetensors"] = folder / "adapter.safetensors"
            files[arm + ".json"] = folder / "state.json"
            info[arm] = generation["manifest"]
        result = store.publish_generation(name, step, files, info)
    save(
        OUT / "matched" / f"{step:05d}.json",
        {
            "step": step,
            "manifest": result["manifest"],
            "optimizer_parents": info,
            "archive_seconds": time.monotonic() - started,
        },
    )


def forecast():
    old = read("docs/measurements/native-pair-probe/decision.json")[
        "native_stage_estimates"
    ]
    spent = sum(
        r["seconds"]
        for p in (OUT / "charges").glob("*.json")
        if (r := read(p))["stage"] == "pair"
    )
    remaining = 0
    history = {}
    from scripts.paired_successor_data import stage

    for arm in ("mixed", "twin"):
        logs = [read(p) for p in sorted((OUT / "train" / arm).glob("*.json"))]
        d = {}
        for log in logs:
            for u in log["updates"]:
                d.setdefault(u["stage"], []).append(u["seconds"])
        measured = {k: median(v) for k, v in d.items()}
        ratio = (
            median(
                [
                    v / old[arm]["measured_update_seconds"][str(k)]
                    for k, v in measured.items()
                ]
            )
            if measured
            else 1
        )
        t = {
            k: measured.get(k, old[arm]["measured_update_seconds"][str(k)] * ratio)
            for k in range(7)
        }
        remaining += sum(t[stage(i)] for i in range(horizon(arm) + 1, 5001))
        history[arm] = dict(step=horizon(arm), stage_seconds=t)
    result = dict(
        spent=spent,
        training_remaining=remaining,
        arms=history,
        forecast_with_eval_and_overhead=spent + remaining + 3000,
    )
    save(OUT / "forecast.json", result)
    save(
        OUT / "forecasts" / f"{horizon('mixed'):05d}-{horizon('twin'):05d}.json", result
    )
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--through", type=int, default=5000)
    target = ap.parse_args().through
    assert 1 <= target <= 5000
    if not read(OUT / "drift.json")["decision"].startswith("Proceed"):
        raise ValueError("unqualified")
    while min(horizon(a) for a in ("mixed", "twin")) < target:
        preserve_common()
        arm = min(("mixed", "twin"), key=horizon)
        if forecast()["spent"] > 21000:
            break
        until = min(target, (horizon(arm) // 250 + 1) * 250)
        cmd = [
            sys.executable,
            "-m",
            "scripts.paired_successor",
            arm,
            "--until",
            str(until),
        ]
        for attempt in range(3):
            if attempt or not healthy():
                limit = time.monotonic() + 600
                since = None
                while since is None or time.monotonic() - since < 60:
                    if time.monotonic() > limit:
                        raise RuntimeError("persistently pressured")
                    since = (since or time.monotonic()) if healthy() else None
                    time.sleep(5)
            p = subprocess.run(cmd, env=dict(os.environ, PYTHONHASHSEED="0"))
            if p.returncode == 0:
                break
            last = max(
                (OUT / "charges").glob("*.json"), key=lambda p: p.stat().st_mtime
            )
            r = read(last)
            snap = r.get("last", r["initial"])
            retryable = snap["pressure"] != 1 or snap["available"] < 1.5 * 2**30
            if (
                not retryable
                or attempt == 2
                or "DevelopmentLimit" not in r.get("reason", "")
            ):
                raise RuntimeError(r)
    preserve_common()
    forecast()


if __name__ == "__main__":
    main()
