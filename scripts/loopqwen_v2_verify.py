"""Run affected regression modules in isolated leased native processes with live guards."""

import argparse
import ast
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from loopqwen.io import digest, read, save
from loopqwen.worker import child_lease
from scripts.loopqwen_v2_common import REPORT, charged
from scripts.middle_depth_cold import GUARD

MODULES = (
    "test_loopqwen_v2",
    "test_visit_residual",
    "test_future_refinement",
    "test_offloaded_prefill",
    "test_reserved_cache",
    "test_portable_comparison",
    "test_tool_cli_release",
    "test_resumed_research",
    "test_standard_benchmark_receipts",
)


def run(modules=MODULES):
    with charged("verify", "affected-tests") as guard, TemporaryDirectory() as work:
        for name in modules:
            path = Path("tests") / (name + ".py")
            # Release all native model allocations between real public-CLI cases.
            targets = [str(path)]
            if name == "test_tool_cli_release":
                targets = [
                    f"{path}::{node.name}"
                    for node in ast.parse(path.read_text()).body
                    if isinstance(node, ast.FunctionDef)
                    and node.name.startswith("test_")
                ]
            if name == "test_tool_cli_release":
                # Run the largest dual-checkpoint case first in a cold process.
                targets.sort(
                    key=lambda target: "generate_compares_user_file" not in target
                )
            parts = []
            for target in targets:
                part = verify_target(target, guard, Path(work))
                parts.append(part)
                if len(targets) > 1:
                    save(
                        REPORT / "tests/cases" / (target.split("::")[1] + ".json"), part
                    )
            result = dict(
                exit=0,
                output="".join(part["output"] for part in parts),
                seconds=sum(part["seconds"] for part in parts),
                source=digest(path),
                peak_bytes=max(part.get("peak_bytes", 0) for part in parts),
                cases=parts,
            )
            save(REPORT / "tests" / (name + ".json"), result)


def verify_target(target, guard, work):
    env = child_lease()
    env["env"].update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        LOOPQWEN_COLD_METRICS=str(Path(work) / "peak.json"),
    )
    tick = monotonic()
    with (
        (Path(work) / "output").open("w") as stdout,
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                GUARD + "\nimport pytest\nsys.exit(pytest.main(sys.argv[1:]))",
                "-q",
                "--disable-warnings",
                target,
            ],
            stdout=stdout,
            stderr=subprocess.STDOUT,
            **env,
        ) as proc,
    ):
        try:
            while proc.poll() is None:
                guard()
                sleep(0.25)
        except BaseException:
            proc.terminate()
            raise
    text = (Path(work) / "output").read_text()
    result = dict(
        exit=proc.returncode,
        output=text,
        seconds=monotonic() - tick,
        target=target,
    )
    peak = Path(work) / "peak.json"
    if peak.exists():
        result["peak_bytes"] = read(peak)["peak_bytes"]
        peak.unlink()
    print(target, proc.returncode, text.splitlines()[-1], flush=True)
    if proc.returncode:
        raise RuntimeError(text)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", choices=MODULES, action="append")
    run(parser.parse_args().module or MODULES)
