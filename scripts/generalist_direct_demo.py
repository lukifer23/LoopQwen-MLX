"""Exercise the publisher's direct template from the installed command in an empty directory."""

import json
import subprocess
import tempfile
import time
from pathlib import Path

from loopqwen import REVISION
from loopqwen.io import digest, read, save
from loopqwen.middle_depth import INSTRUCTION_SHA
from loopqwen.worker import child_lease
from scripts.generalist_fit import BUDGET, RELEASE
from scripts.generalist_material import DATA, OUT
from scripts.generalist_score import grade
from scripts.middle_depth_budget import worker


def demonstrate():
    arm = "preference-12031-2048-q8"
    weights = (RELEASE / "preference-12031-2048.safetensors").resolve()
    readers = [
        ("base", ["--base"], REVISION, 16),
        ("instruct-q4", ["--instruct"], INSTRUCTION_SHA, 4),
        (arm, ["--weights", str(weights), "--bits", "8"], digest(weights), 8),
    ]
    cli = Path("outputs/generalist-demo-env-direct/bin/loopqwen").resolve()
    wheel_dir = Path("outputs/generalist-wheel-direct")
    (wheel,) = wheel_dir.glob("*.whl")
    cases = read(DATA / "development.json")
    cases = [
        next(r for r in cases if r["family"] == family)
        for family in ("story-comprehension", "commonsense", "science")
    ]
    if any(r["cap"] != 192 for r in cases):
        raise ValueError("Expected shared 192-token enrolled allowance")
    stdin = "".join(
        json.dumps({k: r[k] for k in ("id", "prompt")}) + "\n" for r in cases
    )
    results = {}
    with (
        tempfile.TemporaryDirectory() as tmp,
        worker(
            "eval",
            "generalist-installed-native-direct",
            root=OUT,
            budgets=BUDGET,
            group_budget=("generalist-installed-native-direct", 90),
        ) as guard,
    ):
        kwargs = child_lease()
        kwargs["env"].pop("PYTHONPATH", None)
        kwargs["env"]["HF_HUB_OFFLINE"] = "1"
        package = Path(
            subprocess.check_output(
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
        )
        if not package.is_relative_to(cli.parent.parent):
            raise ValueError("Foreign installation")
        for name, model_args, expected_sha, bits in readers:
            guard()
            paths = sorted(
                (OUT / "generation/development/native-direct/batch-8" / name).glob(
                    "*.json"
                )
            )
            reference = {r["id"]: r for p in paths for r in read(p)["rows"]}
            if len(reference) != 224:
                raise ValueError("Complete native comparison required")
            command = [
                str(cli),
                "generalist",
                *model_args,
                "--direct-answer",
                "--requests-jsonl",
                "-",
                "--max-tokens",
                "192",
            ]
            start = time.monotonic()
            proc = subprocess.run(
                command,
                input=stdin,
                capture_output=True,
                text=True,
                cwd=tmp,
                check=True,
                timeout=55,
                **kwargs,
            )
            elapsed = time.monotonic() - start
            answers = [json.loads(line) for line in proc.stdout.splitlines()]
            for case, reply in zip(cases, answers, strict=True):
                ref = reference[case["id"]]
                if (
                    reply["release"] != expected_sha
                    or reply["protocol"] != "native-direct"
                    or reply["id"] != case["id"]
                    or reply["bits"] != bits
                    or reply["answer"] != reply["text"].strip()
                ):
                    raise ValueError("Different reader, request or text delivery")
                reply["matches_batch8_text"] = reply["text"] == ref["text"]
                reply["installed_exact"] = grade(case, reply["answer"])
                reply["batch8_exact"] = grade(case, ref["visible"])
            results[name] = {
                "command": command,
                "seconds": elapsed,
                "replies": answers,
                "reference_batches": {
                    p.name: digest(p)
                    for p in paths
                    if any(r["id"] in {c["id"] for c in cases} for r in read(p)["rows"])
                },
            }
    save(
        OUT / "revision-campaign/installed-native-direct.json",
        {
            "wheel": digest(wheel),
            "wheel_bytes": wheel.stat().st_size,
            "installed_package": str(package),
            "install_log": digest(wheel_dir / "install.log"),
            "requests": [{k: c[k] for k in ("id", "prompt", "gold")} for c in cases],
            "results": results,
            "scope": "First enrolled 192-token request in each of three families. One cold installed process per reader, fresh native cache per later request. Comparison with a batch of eight may differ numerically.",
        },
    )
    print(
        {
            name: (
                round(v["seconds"], 2),
                sum(r["installed_exact"] for r in v["replies"]),
                sum(r["matches_batch8_text"] for r in v["replies"]),
            )
            for name, v in results.items()
        }
    )


if __name__ == "__main__":
    demonstrate()
