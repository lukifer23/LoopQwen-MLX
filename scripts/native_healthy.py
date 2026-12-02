"""Run a single registered native worker after consecutive normal-pressure samples."""

import argparse
import os
import shutil
import subprocess
import sys
import time

import psutil

GIB = 2**30


def healthy():
    return (
        subprocess.check_output(
            ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True
        ).strip()
        == "1"
        and psutil.virtual_memory().available >= 1.5 * GIB
        and shutil.disk_usage(".").free >= 24 * GIB
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "module",
        choices=[
            "scripts.native_handoff",
            "scripts.native_pair_probe",
            "scripts.loopqwen_n2",
        ],
    )
    args, rest = ap.parse_known_args()
    runner = """import runpy,sys
from scripts.middle_depth_budget import DevelopmentLimit
module=sys.argv.pop(1)
try:
    runpy.run_module(module,run_name='__main__')
except DevelopmentLimit as exc:
    s=exc.snapshot
    if exc.remaining_seconds>0 and (s['pressure']!=1 or s['available']<1.5*2**30):
        print(str(exc),file=sys.stderr)
        sys.exit(75)
    raise
"""
    for attempt in range(3):
        limit = time.monotonic() + 600
        since = None
        while time.monotonic() < limit:
            if healthy():
                since = time.monotonic() if since is None else since
                if time.monotonic() - since >= 60:
                    break
            else:
                since = None
            time.sleep(5)
        else:
            raise SystemExit("No sustained healthy minute within ten minutes")
        proc = subprocess.run(
            [sys.executable, "-c", runner, args.module, *rest],
            check=False,
            env=os.environ,
        )
        if proc.returncode != 75 or attempt == 2:
            raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
