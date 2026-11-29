"""Run affected regression modules in isolated leased native processes with live guards."""

import os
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


def run():
    with charged("verify", "affected-tests") as guard, TemporaryDirectory() as work:
        for name in MODULES:
            path = Path("tests") / (name + ".py")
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
                        str(path),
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
                source=digest(path),
            )
            peak = Path(work) / "peak.json"
            if peak.exists():
                result["peak_bytes"] = read(peak)["peak_bytes"]
                peak.unlink()
            save(REPORT / "tests" / (name + ".json"), result)
            print(name, proc.returncode, text.splitlines()[-1], flush=True)
            if proc.returncode:
                raise RuntimeError(text)


if __name__ == "__main__":
    run()
