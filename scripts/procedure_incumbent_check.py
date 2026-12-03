"""Verify the original R1 release commands without modifying their historical evidence."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from loopqwen.io import read, save, digest

ROOT = Path(__file__).resolve().parents[1]


def run():
    report = {}
    with tempfile.TemporaryDirectory() as scratch:
        tmp = Path(scratch)
        for name in ("adapters", "exports", "research"):
            (tmp / name).symlink_to(ROOT / name, target_is_directory=True)
        out = Path("docs/measurements/routing-successor")
        (tmp / out).mkdir(parents=True)
        for f in ("band.json",):
            src = ROOT / out / f
            if src.exists():
                (tmp / out / f).write_bytes(src.read_bytes())
        for arm in ("k1", "k2"):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.routing_successor_export",
                    "--verify",
                    arm,
                ],
                cwd=tmp,
                env=dict(os.environ, PYTHONPATH=str(ROOT)),
                check=True,
            )
            file = out / "release-example" / (arm + ".json")
            current = read(tmp / file)
            frozen = ROOT / "adapters/routing-successor" / (arm + ".safetensors")
            if (
                current["adapter"] != digest(frozen)
                or not current["prediction"]["text"]
            ):
                raise ValueError(arm)
            report[arm] = dict(release_sha=digest(frozen), fresh=current)
        report["charges"] = [read(p) for p in (tmp / out / "charges").glob("*.json")]
    save(ROOT / "docs/measurements/procedure/incumbent-cli.json", report)


if __name__ == "__main__":
    run()
