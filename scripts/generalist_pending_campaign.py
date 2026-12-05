"""Run the already enrolled independent Mac jobs serially after the active calculation campaign."""

import argparse
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

from loopqwen.io import read, save

DIRECTORY = Path("outputs/generalist-pending")
HISTORY = Path("docs/measurements/generalist/pending-campaign.json")
STAGES = (
    ("calculator_transfer", "run"),
    ("prompt_lookup_native", "preference-12031-2048-q8"),
    ("prompt_lookup_native", "preference-28019-2048-q8"),
    ("prompt_lookup_native", "base"),
    ("grounded_campaign",),
    ("strong_content", "run"),
    ("revision_service",),
    ("delivery_campaign",),
    ("anchor_campaign",),
)


def active(pid, created):
    try:
        p = psutil.Process(pid)
        return (
            p
            if abs(p.create_time() - created) < 0.001
            and p.is_running()
            and p.status() != psutil.STATUS_ZOMBIE
            else None
        )
    except psutil.NoSuchProcess:
        return None


def campaign(predecessor, wait_for_controller=False):
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    with (DIRECTORY / "controller.lock").open("a+") as lock:
        fcntl.flock(
            lock,
            fcntl.LOCK_EX if wait_for_controller else fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
        previous = DIRECTORY / "predecessor.json"
        if predecessor is not None:
            p = psutil.Process(predecessor)
            if p.cwd() != str(Path.cwd()) or p.cmdline()[1:4] != [
                "-u",
                "-m",
                "scripts.generalist_calculator_campaign",
            ]:
                raise ValueError("Expected the active local calculator campaign")
            identity = {
                "pid": p.pid,
                "created": p.create_time(),
                "command": p.cmdline(),
            }
            if previous.exists() and read(previous) != identity:
                raise ValueError("Different recorded predecessor")
            save(previous, identity)
        if previous.exists():
            identity = read(previous)
            p = active(identity["pid"], identity["created"])
            if p:
                print("Waiting for enrolled calculation campaign", p.pid, flush=True)
                p.wait()
        # An interrupted fit still leaves the independent installed and training jobs eligible.
        history = read(HISTORY) if HISTORY.exists() else []
        for step in STAGES:
            command = [
                sys.executable,
                "-u",
                "-m",
                "scripts.generalist_" + step[0],
                *step[1:],
            ]
            attempts = [r for r in history if r["step"] == list(step)]
            if any(r.get("returncode") == 0 for r in attempts):
                continue
            # A previous controller may have died while its native child was running.
            # Let the child finish and allow the experiment's own resume logic to reconcile it.
            if attempts and "returncode" not in attempts[-1]:
                last = attempts[-1]
                p = active(last["pid"], last["created"])
                if p:
                    if p.cmdline() != command:
                        raise ValueError("Child command changed")
                    p.wait()
                last["adopted_exit_status_unknown"] = True
            log = DIRECTORY / ("-".join(step) + ".log")
            with log.open("a") as stream:
                started = time.time()
                child = subprocess.Popen(
                    command,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, "LOOPQWEN_WAIT_FOR_IDLE": "1"},
                )
                r = {
                    "step": list(step),
                    "command": command,
                    "started": started,
                    "pid": child.pid,
                    "created": psutil.Process(child.pid).create_time(),
                    "log": str(log),
                }
                history.append(r)
                save(HISTORY, history)
                r["returncode"] = child.wait()
                r["wall_seconds"] = time.time() - started
                save(HISTORY, history)
                print(step, r["returncode"], flush=True)
        if any(
            not any(
                r["step"] == list(step) and r.get("returncode") == 0 for r in history
            )
            for step in STAGES
        ):
            raise RuntimeError("One or more independent campaigns recorded a failure")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after-calculator-pid", type=int)
    parser.add_argument("--wait-for-controller", action="store_true")
    args = parser.parse_args()
    campaign(args.after_calculator_pid, args.wait_for_controller)
