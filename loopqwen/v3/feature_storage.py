"""Losslessly store a published V3 float32 payload when every low halfword is zero."""

import argparse
import fcntl
import hashlib
import json
import os
import stat
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from loopqwen.io import digest, read
from loopqwen.store import atomic_write, fsync_dir, full_fsync

NAMES = ("evidence.npy", "targets.npy")
BLOCK = 4 << 20


class CacheError(RuntimeError):
    pass


def sidecar(path):
    return path.with_name(path.name + ".high16")


def expand(data):
    return (np.frombuffer(data, dtype="<u2").astype("<u4") << 16).tobytes()


def chunks(handle):
    while data := handle.read(BLOCK):
        yield data


def nocache(f):
    if hasattr(fcntl, "F_NOCACHE"):
        try:
            fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
        except OSError:
            pass
    return f


def checked_hash(path, packed, expected):
    h = hashlib.sha256()
    with path.open("rb") as inp:
        nocache(inp)
        for data in chunks(inp):
            h.update(expand(data) if packed else data)
    if h.hexdigest() != expected:
        raise CacheError(f"Restored payload digest differs for {path}")


class Payload:
    """Serve the original float32 rows with bounded positional reads in either format."""

    def __init__(self, path, hidden, info, verify_digest):
        self.packed = False
        try:
            self.handle = path.open("rb", buffering=0)
        except FileNotFoundError:
            try:
                self.handle = sidecar(path).open("rb", buffering=0)
            except FileNotFoundError:
                self.handle = path.open("rb", buffering=0)
            else:
                self.packed = True
        self.hidden = hidden
        self.fd = nocache(self.handle).fileno()
        try:
            size = os.fstat(self.fd).st_size
            if size * (2 if self.packed else 1) != info["bytes"] or info["bytes"] % (
                4 * hidden
            ):
                raise CacheError(f"{path.name} size changed since publication")
            if verify_digest:
                h = hashlib.sha256()
                for data in chunks(self.handle):
                    h.update(expand(data) if self.packed else data)
                if h.hexdigest() != info["sha256"]:
                    raise CacheError(f"{path.name} digest changed since publication")
        except BaseException:
            self.handle.close()
            raise

    def __getitem__(self, span):
        rows = span.stop - span.start
        if rows <= 0:
            return np.zeros((0, self.hidden), np.float32)
        stride = self.hidden * (2 if self.packed else 4)
        raw = os.pread(self.fd, rows * stride, span.start * stride)
        if len(raw) != rows * stride:
            raise CacheError("Short read from a published feature payload")
        return np.frombuffer(expand(raw) if self.packed else raw, dtype="<f4").reshape(
            rows, self.hidden
        )


@contextmanager
def generation(root):
    pointer = (root / "CURRENT.json").read_bytes()
    current = json.loads(pointer)
    name = current["generation"]
    if Path(name).name != name or not name.startswith("gen-"):
        raise CacheError("Invalid generation name")
    directory = root / name
    with_dir = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(with_dir, fcntl.LOCK_EX)
        p = directory / "manifest.json"
        if digest(p) != current["manifest_sha256"]:
            raise CacheError("Unverified generation manifest")
        manifest = read(p)
        if (
            digest(directory / "index.json")
            != manifest["files"]["index.json"]["sha256"]
        ):
            raise CacheError("Index digest mismatch")
        yield directory, manifest, pointer
    finally:
        os.close(with_dir)


def convert(source, dest, info, packing):
    if dest.exists():
        checked_hash(dest, packing, info["sha256"])
        return
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            with source.open("rb") as inp:
                nocache(inp)
                for data in chunks(inp):
                    if packing:
                        words = np.frombuffer(data, dtype="<u4")
                        if np.any(words & 65535):
                            raise CacheError(f"Nonzero low bits in {source}")
                        out.write((words >> 16).astype("<u2").tobytes())
                    else:
                        out.write(expand(data))
            out.flush()
            if tmp.stat().st_size * (2 if packing else 1) != info["bytes"]:
                raise CacheError("Unexpected encoded size")
            checked_hash(tmp, packing, info["sha256"])
            src_stat = source.stat()
            os.fchmod(out.fileno(), stat.S_IMODE(src_stat.st_mode))
            os.utime(tmp, ns=(src_stat.st_atime_ns, src_stat.st_mtime_ns))
            full_fsync(out)
            os.replace(tmp, dest)
            fsync_dir(dest.parent)
        finally:
            tmp.unlink(missing_ok=True)


def pack(root, retire=False, *, expected=None):
    with generation(root) as (directory, manifest, pointer):
        if expected is not None and json.loads(pointer) != expected:
            raise CacheError("Active generation differs from the audited generation")
        for name in NAMES:
            raw = directory / name
            info = manifest["files"][name]
            if raw.exists():
                checked_hash(raw, False, info["sha256"])
            convert(raw, sidecar(raw), info, True)
        if retire:
            for name in NAMES:
                (directory / name).unlink(missing_ok=True)
            fsync_dir(directory)
        return directory


def restore(root, destination):
    with generation(root) as (directory, manifest, pointer):
        if destination is None or destination.resolve() == root.resolve():
            target = directory
            destination = None
        else:
            target = destination / directory.name
            curr = destination / "CURRENT.json"
            if curr.exists() and curr.read_bytes() != pointer:
                raise CacheError("Conflicting restore pointer")
            for name in ("index.json", "manifest.json"):
                p = target / name
                if p.exists() and digest(p) != digest(directory / name):
                    raise CacheError("Conflicting restore metadata")
            target.mkdir(exist_ok=True, parents=True)
        for name in NAMES:
            raw = directory / name
            convert(sidecar(raw), target / name, manifest["files"][name], False)
        if destination is not None:
            for name in ("index.json", "manifest.json"):
                atomic_write(target / name, (directory / name).read_bytes())
            atomic_write(curr, pointer)
        return target


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("pack", "restore"))
    cli.add_argument("root", type=Path)
    cli.add_argument("--retire-verified-originals", action="store_true")
    cli.add_argument("--destination", type=Path)
    a = cli.parse_args()
    if sys.byteorder != "little":
        cli.error("The original native feature layout requires a little-endian host")
    if (
        a.phase == "pack"
        and a.destination
        or a.phase == "restore"
        and a.retire_verified_originals
    ):
        cli.error("Option does not apply to this operation")
    print(
        pack(a.root, a.retire_verified_originals)
        if a.phase == "pack"
        else restore(a.root, a.destination)
    )
