"""Restore one historical download using the verified upstream URL and SHA-256."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from loopqwen.io import digest, read
from loopqwen.worker import acquire

RECEIPT = Path("docs/measurements/loopqwen-v2/storage/legacy-downloads.json")


def restore(path, entry):
    acquire()
    if path.is_symlink():
        raise ValueError(path)
    if path.exists():
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Existing file differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        download = Path(tmp) / "download"
        with urlopen(entry["url"], timeout=120) as response, download.open("xb") as f:
            shutil.copyfileobj(response, f, 2**20)
        if (
            download.stat().st_size != entry["bytes"]
            or digest(download) != entry["sha256"]
        ):
            raise ValueError(f"Download differs from the registered contents: {path}")
        download.rename(path)


if __name__ == "__main__":
    entries = read(RECEIPT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", choices=entries)
    name = parser.parse_args().path
    restore(Path(name), entries[name])
