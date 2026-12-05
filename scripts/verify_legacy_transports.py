"""Reopen retired distributions in new processes with only the anchor and two deltas."""

import subprocess
import sys
import tempfile
import time
from pathlib import Path

from loopqwen.io import digest, read, save
from loopqwen.transport_delta import ANCHOR, ANCHOR_SHA, TARGETS

EXPORTS = Path("exports")
RECEIPT = Path("docs/measurements/generalist/storage/transport-recovery.json")


def verify():
    checks = {}
    for n, (name, (size, sha)) in enumerate(TARGETS.items(), 1):
        source = Path(f"research/results/transport-lossless-{n:02}")
        registered = read(source / "report.json")
        if (registered["bytes"], registered["sha256"]) != (size, sha):
            raise ValueError("Expected original transport qualification")
        patch = (EXPORTS / name).with_suffix(".lqdelta")
        with tempfile.TemporaryDirectory(dir=EXPORTS) as scratch:
            root = Path(scratch)
            (root / ANCHOR).symlink_to((EXPORTS / ANCHOR).resolve())
            (root / patch.name).symlink_to(patch.resolve())
            absent = root / name
            raw = root / "restored.lqzip"
            tick = time.monotonic()
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "loopqwen.transport_delta",
                    "restore",
                    absent,
                    "--output",
                    raw,
                ],
                check=True,
            )
            restored = time.monotonic() - tick
            if raw.stat().st_size != size or digest(raw) != sha:
                raise ValueError("Reconstructed distribution differs")
            raw.unlink()
            tick = time.monotonic()
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "loopqwen.weight_transport",
                    "unpack",
                    absent,
                    root / "unpacked",
                ],
                check=True,
            )
            unpacked = time.monotonic() - tick
            contents = {
                str(p.relative_to(root / "unpacked")): digest(p)
                for p in (root / "unpacked").rglob("*")
                if p.is_file()
            }
            if contents != read(source / "original.json") or absent.exists():
                raise ValueError("Normal unpack differs from original file inventory")
        checks[name] = dict(
            archive=sha,
            bytes=size,
            delta=digest(patch),
            delta_bytes=patch.stat().st_size,
            file_inventory=digest(source / "original.json"),
            files=len(contents),
            restore_seconds=restored,
            normal_unpack_seconds=unpacked,
        )
        print(name, checks[name], flush=True)
    save(
        RECEIPT,
        dict(
            anchor=ANCHOR,
            anchor_sha256=ANCHOR_SHA,
            archives=checks,
            scope="Separate fresh processes per operation from an empty location holding only anchor and delta links. Verified original archive SHA-256, then restored again through the normal unpack CLI and independently hashed every original exported file.",
        ),
    )


if __name__ == "__main__":
    verify()
