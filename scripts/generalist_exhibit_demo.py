"""Run a successful or failed versioned exhibit from a separately installed package."""

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import FOLDER, correct


def demo(cli, index, reader="exhibit-examples"):
    cli, index = cli.resolve(), index.resolve()
    examples = Path("examples/procedure/exhibit-demonstrations.json")
    wheel = next(cli.parents[2].glob("*.whl"), None)
    output = {}
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    env.pop("PYTHONPATH", None)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        pkg = subprocess.check_output(
            [
                cli.with_name("python"),
                "-I",
                "-c",
                "import loopqwen;print(loopqwen.__file__)",
            ],
            cwd=root,
            env=env,
            text=True,
        ).strip()
        if not Path(pkg).is_relative_to(cli.parents[1]):
            raise ValueError("The package must be separately installed")

        def command(*args):
            t = time.perf_counter()
            p = subprocess.run(
                [cli, "procedure", "--store", root / "versions", *args],
                text=True,
                cwd=root,
                env=env,
                capture_output=True,
                check=True,
            )
            return json.loads(p.stdout), time.perf_counter() - t

        cases = read(examples)
        failure = Path("examples/procedure/exhibit-alignment-failure.json")
        if reader == "exhibit-aligned":
            cases.append(read(failure))
        for case in cases:
            source = root / "exhibit.txt"
            old = case["original"]
            a, b = case["edit"]
            if old.count(a) != 1:
                raise ValueError("Nonunique amendment")
            source.write_text(old)
            before, t0 = command("ingest", source)
            source.write_text(old.replace(a, b))
            after, t1 = command("revise", source, "--parent", before["revision"])
            source.write_text("Unrelated source with the same basename.")
            checks = []
            for query, (q, gold) in enumerate(
                zip(case["questions"], case["expected"], strict=True)
            ):
                result, t = command(
                    "compare",
                    before["revision"],
                    after["revision"],
                    q,
                    "--reader",
                    reader,
                    "--example-index",
                    index,
                )
                hits = [
                    correct(r["delivery"]["answer"], target, query == 0)
                    for r, target in zip(result, gold, strict=True)
                ]
                checks.append(
                    {
                        "question": q,
                        "expected": gold,
                        "result": result,
                        "correct": hits,
                        "fresh_process_seconds": t,
                    }
                )
            output[case["name"]] = {
                "source": case["source"],
                "ingested": before,
                "revised": after,
                "write_process_seconds": [t0, t1],
                "checks": checks,
            }
    save(
        FOLDER
        / (
            "installed-exhibits.json"
            if reader == "exhibit-examples"
            else "installed-exhibit-alignment.json"
        ),
        {
            "installed_package": pkg,
            "wheel_sha256": digest(wheel) if wheel else None,
            "index_sha256": digest(index),
            "examples_sha256": digest(examples),
            **(
                {"additional_failure_sha256": digest(failure)}
                if reader == "exhibit-aligned"
                else {}
            ),
            "results": output,
        },
    )
    for k, v in output.items():
        print(
            k,
            [[r["delivery"]["answer"] for r in x["result"]] for x in v["checks"]],
            [x["correct"] for x in v["checks"]],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cli", required=True, type=Path)
    p.add_argument(
        "--index",
        type=Path,
        default=Path("research/data/generalist-exhibit-examples.sqlite"),
    )
    p.add_argument(
        "--reader",
        choices=("exhibit-examples", "exhibit-aligned"),
        default="exhibit-examples",
    )
    args = p.parse_args()
    demo(args.cli, args.index, args.reader)
