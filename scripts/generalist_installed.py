"""Run fresh installed CLI processes on original everyday requests and retain the deliveries."""

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from loopqwen import REVISION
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


def run(arm, comparison_build=False, visits_build=False):
    suffix = "-visits" if visits_build else "-comparison" if comparison_build else ""
    cli = (Path("outputs/generalist-demo-env" + suffix) / "bin/loopqwen").resolve()
    python = cli.with_name("python")
    wheel = (
        Path("outputs/generalist-wheel" + suffix) / "loopqwen-0.1.0-py3-none-any.whl"
    )
    single = arm.endswith("-once")
    if single and not visits_build:
        raise ValueError("The single visit requires the installed --visits-build")
    release, bits = serving_arm(arm.removesuffix("-once"))
    if release is None and not (comparison_build or visits_build):
        raise ValueError("Use --comparison-build to run the installed Base control")
    selection = ["--weights", str(release.resolve())] if release else ["--base"]
    if single:
        selection.append("--single-visit")
    identity = digest(release) if release else REVISION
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
                *selection,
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
            if v["release"] != identity or (
                (comparison_build or visits_build) and v["bits"] != (bits or 16)
            ):
                raise ValueError("Loaded release differs")
            if visits_build and v["attention_layer_19_visits"] != (
                1 if single or not release else 2
            ):
                raise ValueError("Installed runtime used a different visit schedule")
            observations.append(
                {
                    "id": label,
                    "prompt": request,
                    "process_seconds": time.monotonic() - begin,
                    **v,
                }
            )
    save(
        OUT / ("installed" + suffix) / (arm + ".json"),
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
    build = p.add_mutually_exclusive_group()
    build.add_argument("--comparison-build", action="store_true")
    build.add_argument("--visits-build", action="store_true")
    run(**vars(p.parse_args()))
