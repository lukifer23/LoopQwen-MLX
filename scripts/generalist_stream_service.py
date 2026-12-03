"""Measure process reuse and isolate request order in a real offline installation."""

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

from loopqwen import REVISION
from loopqwen.io import digest, read, save
from loopqwen.worker import child_lease
from scripts.generalist_evaluate import serving_arm
from scripts.generalist_fit import BUDGET
from scripts.generalist_installed import CASES
from scripts.generalist_material import OUT, ROOT
from scripts.middle_depth_budget import worker


def measure(arm):
    cli = Path("outputs/generalist-demo-env-stream/bin/loopqwen").resolve()
    wheel = Path("outputs/generalist-wheel-stream/loopqwen-0.1.0-py3-none-any.whl")
    release, bits = serving_arm(arm)
    identity = {
        "model": digest(release) if release else REVISION,
        "wheel": digest(wheel),
        "dependencies": digest(wheel.parent / "requirements.txt"),
        "design": digest(ROOT / "installed-stream.md"),
        "cases": dict(CASES),
    }
    dest = OUT / "installed-stream" / (arm + ".json")
    if dest.exists():
        if read(dest)["identity"] != identity:
            raise ValueError("The installed comparison changed")
        return
    selection = ["--weights", str(release.resolve())] if release else ["--base"]
    args = [
        cli,
        "generalist",
        *selection,
        "--bits",
        str(bits or 16),
        "--max-tokens",
        "384",
    ]
    reference = {}
    trials = []
    with (
        worker(
            "eval",
            "generalist-installed-stream-" + arm,
            root=OUT,
            budgets=BUDGET,
            group_budget=("generalist-installed-stream", 240),
        ) as guard,
        tempfile.TemporaryDirectory() as tmp,
    ):
        kwargs = child_lease()
        kwargs["env"].pop("PYTHONPATH", None)
        kwargs["env"]["HF_HUB_OFFLINE"] = "1"
        package = subprocess.check_output(
            [
                cli.with_name("python"),
                "-I",
                "-c",
                "import loopqwen;print(loopqwen.__file__)",
            ],
            cwd=tmp,
            text=True,
            **kwargs,
        ).strip()
        if not Path(package).is_relative_to(cli.parent.parent):
            raise ValueError("Process imported outside the isolated installation")
        for reverse in (False, True):
            items = CASES[::-1] if reverse else CASES
            for stream in (True, False) if reverse else (False, True):
                batches = [items] if stream else [[case] for case in items]
                replies = []
                seconds = 0
                for group in batches:
                    guard(force=True)
                    stdin = (
                        "".join(
                            json.dumps({"id": k, "prompt": p}) + "\n" for k, p in group
                        )
                        if stream
                        else None
                    )
                    mode = (
                        ["--requests-jsonl", "-"]
                        if stream
                        else ["--prompt", group[0][1]]
                    )
                    start = time.monotonic()
                    output = subprocess.run(
                        [*args, *mode],
                        check=False,
                        input=stdin,
                        capture_output=True,
                        cwd=tmp,
                        text=True,
                        timeout=90,
                        **kwargs,
                    )
                    seconds += time.monotonic() - start
                    if output.returncode:
                        raise RuntimeError(output.stderr)
                    batch = (
                        [json.loads(line) for line in output.stdout.splitlines()]
                        if stream
                        else [json.loads(output.stdout)]
                    )
                    for j, ((key, _), r) in enumerate(zip(group, batch, strict=True)):
                        if stream and (
                            r["id"] != key or (r["load_seconds"] > 0) != (j == 0)
                        ):
                            raise ValueError(
                                "Wrong stream request or repeated model load"
                            )
                        if (
                            r["release"],
                            r["bits"],
                            r["attention_layer_19_visits"],
                        ) != (identity["model"], bits or 16, 2 if release else 1):
                            raise ValueError("Wrong installed reader")
                        decision = {
                            k: r[k]
                            for k in (
                                "text",
                                "answer",
                                "finished",
                                "generated_tokens",
                                "prompt_tokens",
                            )
                        }
                        same = reference.setdefault(key, decision) == decision
                        replies.append({**r, "id": key, "identical_to_first": same})
                trials.append(
                    {
                        "stream": stream,
                        "reversed": reverse,
                        "process_seconds": seconds,
                        "replies": replies,
                    }
                )
    totals = [
        sum(t["process_seconds"] for t in trials if t["stream"] == mode)
        for mode in (False, True)
    ]
    exact = all(r["identical_to_first"] for t in trials for r in t["replies"])
    save(
        dest,
        {
            "identity": identity,
            "trials": trials,
            "installed_module": package,
            "fresh_seconds": totals[0],
            "stream_seconds": totals[1],
            "identical_deliveries": exact,
            "passed_installed_threshold": exact and totals[1] <= 0.8 * totals[0],
        },
    )
    print(arm, totals, exact)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    measure(p.parse_args().arm)
