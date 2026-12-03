"""Run fresh installed CLI processes on original everyday requests and retain the deliveries."""

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from loopqwen.io import digest, save
from scripts.generalist_evaluate import serving_arm
from scripts.generalist_material import OUT

CASES = [
    (
        "reschedule",
        "The committee moved its orientation meeting from May 4 to May 7. The room is still Cedar. Write a one-sentence notice giving the new date and room.",
    ),
    (
        "remaining-time",
        "I booked a room for 90 minutes. Set aside 12 minutes for setup and 18 for cleanup. Four speakers share the rest equally. How many minutes does each speaker get?",
    ),
    (
        "open-question",
        "Maintenance log: the pump was inspected in April. No repair date has been entered. Has a repair been scheduled? Answer only from the log and identify any missing information.",
    ),
]


def run(arm):
    cli = Path("outputs/generalist-demo-env/bin/loopqwen").resolve()
    python = cli.with_name("python")
    wheel = Path("outputs/generalist-wheel/loopqwen-0.1.0-py3-none-any.whl")
    release, bits = serving_arm(arm)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["HF_HUB_OFFLINE"] = "1"
    observations = []
    with tempfile.TemporaryDirectory() as tmp:
        pkg = subprocess.check_output(
            [python, "-I", "-c", "import loopqwen;print(loopqwen.__file__)"],
            cwd=tmp,
            env=env,
            text=True,
        ).strip()
        if not Path(pkg).is_relative_to(cli.parent.parent):
            raise ValueError("CLI imported code outside the installed environment")
        for i, (label, request) in enumerate(CASES):
            args = [
                str(cli),
                "generalist",
                "--weights",
                str(release.resolve()),
                "--bits",
                str(bits or 16),
                "--max-tokens",
                "384",
            ]
            if i % 2 == 0:
                path = Path(tmp) / "request.txt"
                path.write_text(request)
                args += ["--prompt-file", str(path)]
            else:
                args += ["--prompt", request]
            begin = time.monotonic()
            proc = subprocess.run(
                args, cwd=tmp, env=env, check=True, capture_output=True, text=True
            )
            v = json.loads(proc.stdout)
            if v["release"] != digest(release):
                raise ValueError("Loaded release differs")
            observations.append(
                {
                    "id": label,
                    "prompt": request,
                    "process_seconds": time.monotonic() - begin,
                    **v,
                }
            )
    save(
        OUT / "installed" / (arm + ".json"),
        {
            "arm": arm,
            "wheel_sha256": digest(wheel),
            "installed_module": pkg,
            "locked_requirements_sha256": digest(wheel.parent / "requirements.txt"),
            "hf_offline": True,
            "cases": observations,
        },
    )
    for v in observations:
        print(v["id"], v["answer"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    run(p.parse_args().arm)
