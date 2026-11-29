"""Cold-pack retired feature payloads against the published per-file SHA-256 indexes."""

import argparse
import fcntl
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from loopqwen.io import digest, save

STUDIES = (
    "repair-query-features-01",
    "conditional-features-01",
    "contrastive-language-features-01",
    "contrastive-table-features-01",
)
COLD = Path("outputs/cold-features")
CACHE = Path("checkpoints/research")
REPORT = Path("docs/measurements/loopqwen-v2/storage")


def index(name):
    path = Path("research/results") / name / "feature-index.json.gz"
    with gzip.open(path, "rt") as f:
        rows = json.load(f)
    expected = {r["file"]: r for r in rows}
    if len(expected) != len(rows) or any(Path(k).name != k for k in expected):
        raise ValueError("Invalid published feature index")
    return path, expected


def check_archive(archive, expected, destination=None):
    seen = set()
    with subprocess.Popen(["zstd", "-qdc", str(archive)], stdout=subprocess.PIPE) as z:
        try:
            with tarfile.open(fileobj=z.stdout, mode="r|") as tar:
                for member in tar:
                    key = member.name.removeprefix("./")
                    if key == "." and member.isdir():
                        continue
                    if key not in expected or key in seen or not member.isfile():
                        raise ValueError(member.name)
                    row = expected[key]
                    if member.size != row["bytes"]:
                        raise ValueError(key)
                    stream = tar.extractfile(member)
                    if destination is None:
                        sha = hashlib.file_digest(stream, "sha256").hexdigest()
                    else:
                        path = destination / key
                        with path.open("xb") as f:
                            shutil.copyfileobj(stream, f)
                        sha = digest(path)
                    if sha != row["sha256"]:
                        raise ValueError("Archived payload differs: " + key)
                    seen.add(key)
            # Consume the tar trailer before requiring a successful decoder exit.
            while z.stdout.read(1024 * 1024):
                pass
        except BaseException:
            z.kill()
            raise
        if z.wait() or seen != expected.keys():
            raise ValueError("Incomplete archive")


def run(name, action, cold=COLD):
    source, expected = index(name)
    folder = CACHE / name / "positions"
    raw = sum(r["bytes"] for r in expected.values())
    archive = cold / (name + ".tar.zst")
    if action == "inspect":
        print(name, len(expected), raw, folder.is_dir(), archive.is_file(), flush=True)
        return
    if action == "verify":
        check_archive(archive, expected)
        print(name, len(expected), "member hashes verified", flush=True)
        return
    if action == "restore":
        if folder.exists():
            if {p.name for p in folder.iterdir()} != expected.keys() or any(
                digest(folder / k) != v["sha256"] for k, v in expected.items()
            ):
                raise ValueError("Existing cache differs")
            return
        with TemporaryDirectory(dir=folder.parent) as tmp:
            ready = Path(tmp) / "positions"
            ready.mkdir()
            check_archive(archive, expected, ready)
            ready.rename(folder)
        return
    if folder.exists() and (
        folder.is_symlink()
        or {p.name for p in folder.iterdir()} != expected.keys()
        or any(p.is_symlink() or not p.is_file() for p in folder.iterdir())
    ):
        raise ValueError("Unexpected cache members")
    if not archive.exists():
        if not folder.is_dir() or shutil.disk_usage(cold).free < raw + 24 * 2**30:
            raise ValueError("Missing source or insufficient staging space")
        with TemporaryDirectory(dir=cold) as tmp:
            draft = Path(tmp) / "packed.tar.zst"
            env = dict(os.environ, COPYFILE_DISABLE="1")
            with subprocess.Popen(
                ["tar", "--no-xattrs", "-C", str(folder), "-cf", "-", "."],
                stdout=subprocess.PIPE,
                env=env,
            ) as tar:
                subprocess.run(
                    ["zstd", "-q", "-3", "-T1", "-o", str(draft)],
                    stdin=tar.stdout,
                    check=True,
                )
                if tar.wait():
                    raise ValueError("tar failed")
            check_archive(draft, expected)
            draft.rename(archive)
    else:
        check_archive(archive, expected)
    proof = {
        "study": name,
        "files": len(expected),
        "index": digest(source),
        "archive": str(archive),
        "sha256": digest(archive),
        "raw_bytes": raw,
        "archive_bytes": archive.stat().st_size,
        "verified_all_members": True,
    }
    if folder.is_dir():
        # A changed local payload is never removed on the strength of an older archive.
        for key, row in expected.items():
            p = folder / key
            if digest(p) != row["sha256"]:
                raise ValueError("Local cache differs: " + key)
        if {p.name for p in folder.iterdir()} != expected.keys():
            raise ValueError("Cache gained members")
        retiring = folder.with_name(".retiring-verified-positions")
        folder.rename(retiring)
    retiring = folder.with_name(".retiring-verified-positions")
    if retiring.exists():
        # Resume after an interrupted unlink without exposing a partial live cache.
        members = list(retiring.iterdir())
        if any(
            p.name not in expected or p.is_symlink() or not p.is_file() for p in members
        ):
            raise ValueError("Unexpected quarantined member")
        for p in members:
            p.unlink()
        retiring.rmdir()
    save(REPORT / (name + ".json"), proof)
    print(name, raw, proof["archive_bytes"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("inspect", "pack", "restore", "verify"))
    p.add_argument(
        "studies", nargs="*", help="Default: all four registered feature caches"
    )
    p.add_argument(
        "--archive-dir",
        type=Path,
        default=COLD,
        help="Local or mounted archive directory",
    )
    a = p.parse_args()
    names = a.studies or STUDIES
    if not set(names) <= set(STUDIES):
        p.error("Unknown historical feature cache")
    if a.action == "inspect":
        for n in names:
            run(n, a.action, a.archive_dir)
    else:
        a.archive_dir.mkdir(parents=True, exist_ok=True)
        with (a.archive_dir / ".maintenance.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for n in names:
                run(n, a.action, a.archive_dir)
