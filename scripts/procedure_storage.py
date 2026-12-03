"""Archive the V3 GPU capture with a verified fresh restore; preserve its checkout path on restore."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path
from loopqwen.io import save, read, digest

SOURCE = Path("checkpoints/loopqwen-v3/qualify/metal-capture.gputrace")
ARCHIVE = Path("outputs/procedure-storage/metal-capture.gputrace.zip")
RECEIPT = Path("docs/measurements/procedure/capture-storage.json")


def inventory(directory):
    result = {}
    for p in directory.rglob("*"):
        if p.is_symlink():
            target = os.readlink(p)
            if Path(target).name != target or not p.resolve().is_relative_to(
                directory.resolve()
            ):
                raise ValueError(p)
            result[str(p.relative_to(directory))] = [0, "symlink", target]
            continue
        if not (p.is_file() or p.is_dir()):
            raise ValueError(p)
        if p.is_file():
            result[str(p.relative_to(directory))] = [p.stat().st_size, digest(p)]
    if not result:
        raise ValueError("empty capture")
    return result


def archive():
    original = inventory(SOURCE)
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ARCHIVE.parent) as tmp:
        tmp = Path(tmp)
        path = tmp / "capture.zip"
        subprocess.run(
            ["ditto", "-c", "-k", "--keepParent", "--sequesterRsrc", SOURCE, path],
            check=True,
        )
        subprocess.run(["ditto", "-x", "-k", path, tmp / "restored"], check=True)
        if (
            inventory(tmp / "restored" / SOURCE.name) != original
            or inventory(SOURCE) != original
        ):
            raise ValueError("fresh capture restore differs")
        os.replace(path, ARCHIVE)
    save(
        RECEIPT,
        dict(
            source=str(SOURCE),
            archive=str(ARCHIVE),
            sha256=digest(ARCHIVE),
            archive_bytes=ARCHIVE.stat().st_size,
            files=original,
            content_bytes=sum(v[0] for v in original.values()),
            retired=False,
        ),
    )


def recover(action):
    proof = read(RECEIPT)
    if digest(ARCHIVE) != proof["sha256"]:
        raise ValueError("archive digest changed")
    SOURCE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SOURCE.parent) as tmp:
        dest = Path(tmp) / SOURCE.name
        subprocess.run(["ditto", "-x", "-k", ARCHIVE, tmp], check=True)
        if inventory(dest) != proof["files"]:
            raise ValueError("restored capture differs")
        if SOURCE.exists() and inventory(SOURCE) != proof["files"]:
            raise ValueError("working capture differs")
        if action == "retire" and SOURCE.exists():
            SOURCE.rename(Path(tmp) / "retired")
        elif action == "restore" and not SOURCE.exists():
            dest.rename(SOURCE)
    proof["retired"] = not SOURCE.exists()
    save(RECEIPT, proof)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("archive", "retire", "restore"))
    a = p.parse_args()
    archive() if a.action == "archive" else recover(a.action)
