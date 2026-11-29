"""Settle the independent native ledger and index the actual machine, inputs and generations."""

import platform
import subprocess
from collections import defaultdict
from pathlib import Path

from loopqwen.identity import dependencies
from loopqwen.io import digest, read, save
from loopqwen.worker import resources
from scripts.loopqwen_v2_common import REPORT, LIMITS, RUN


def run():
    ledger = sorted((REPORT / "charges").glob("*.json"))
    totals = defaultdict(float)
    records = []
    for path in ledger:
        r = read(path)
        if r["status"] == "running":
            raise RuntimeError("A dispatched attempt remains unsettled")
        totals[r["stage"]] += r["seconds"]
        records.append(
            dict(
                id=path.stem,
                job=r["job"],
                stage=r["stage"],
                status=r["status"],
                seconds=r["seconds"],
                peak=r["final"]["peak"],
                reason=r.get("reason"),
                sha256=digest(path),
            )
        )
    runtime = resources()
    if runtime["gpu_lease"] is not None:
        raise RuntimeError("Release the native lease before archiving")
    info = dict(
        checkout_at_start="e1385b781824865b59c2ce075ca8e9bd39f50adb",
        machine=platform.machine(),
        chip=subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        physical_bytes=int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])),
        macos=platform.mac_ver()[0],
        python=platform.python_version(),
        packages=dependencies(),
        lock=digest(Path("uv.lock")),
        seconds={s: totals[s] for s in LIMITS},
        limits=LIMITS,
        total=sum(totals.values()),
        attempts=records,
        final_resources=runtime,
    )
    save(REPORT / "worker-manifest.json", info)
    print(info["seconds"], info["total"])


if __name__ == "__main__":
    run()
