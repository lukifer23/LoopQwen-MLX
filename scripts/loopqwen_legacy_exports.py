"""Recover old working exports from retained distributions, pinned tensors and small local sidecars."""

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from loopqwen.io import digest, read, save
from loopqwen.weight_transport import unpack
from loopqwen.worker import acquire
from scripts.loopqwen_cleanup_scratch import inventory

COLD = Path("outputs/legacy-export-storage")
LEDGER = Path("docs/measurements/loopqwen-v2/storage/legacy-exports.json")
BASE = Path("exports/standalone-middle-576/base")
PARENT = BASE.with_name("loop")
BIG = 64 * 2**20
BLOCK = 2**20


def folders():
    fixed = {"loopqwen-v2", "standalone-middle-576", "middle-depth"}
    return [
        d
        for d in sorted(Path("exports").iterdir())
        if d.is_dir() and d.name not in fixed
    ] + [
        BASE.with_name("ordinary"),
        Path("outputs/research-artifacts/compact-register-release-candidate"),
    ]


def catalog(sizes):
    refs = {}
    for root in (BASE, PARENT, Path("research/results"), Path("adapters")):
        for p in sorted(root.rglob("*")):
            if p.is_file() and not p.is_symlink() and p.stat().st_size in sizes:
                refs.setdefault(digest(p), ["file", str(p)])
    for p in sorted(Path("exports").glob("*.lqzip")):
        with ZipFile(p) as z:
            for k, v in json.loads(z.read("manifest.json"))["files"].items():
                refs.setdefault(v, ["packed", str(p), k])
    for p in sorted(Path("exports").glob("*.zip")):
        with ZipFile(p) as z:
            for i in z.infolist():
                if not i.is_dir() and i.file_size in sizes:
                    with z.open(i) as f:
                        refs.setdefault(
                            hashlib.file_digest(f, "sha256").hexdigest(),
                            ["zip", str(p), i.filename],
                        )
    return refs


def chunks(f, n):
    while n:
        b = f.read(min(n, BLOCK))
        if not b:
            raise ValueError("Unexpected end of file")
        n -= len(b)
        yield b


def segments(path):
    with path.open("rb") as f:
        head = int.from_bytes(f.read(8), "little")
        if not 0 < head < 32 * 2**20:
            raise ValueError("Invalid safetensors header")
        fields = json.loads(f.read(head))
        start = 8 + head
        ranges = [(0, start)] + [
            (start + a, b - a)
            for a, b in sorted(
                v["data_offsets"] for k, v in fields.items() if k != "__metadata__"
            )
        ]
        end = 0
        for off, n in ranges:
            if off != end or n < 0:
                raise ValueError("Non-contiguous tensor storage")
            f.seek(off)
            h = hashlib.sha256()
            for b in chunks(f, n):
                h.update(b)
            yield h.hexdigest(), off, n
            end += n
        if end != path.stat().st_size:
            raise ValueError("Unaccounted tensor bytes")


def make_archive(folder, archive, refs, tensors):
    entries = {}
    literals = set()
    with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=3) as z:
        for name, p in sorted(inventory(folder).items()):
            st = p.stat()
            sha = digest(p)
            ent = entries[name] = {
                "sha": sha,
                "size": st.st_size,
                "mode": stat.S_IMODE(st.st_mode),
                "mtime": st.st_mtime_ns,
            }
            if sha in refs:
                ent["ref"] = refs[sha]
                continue
            if st.st_size > BIG and p.suffix == ".safetensors":
                parts = list(segments(p))
            else:
                parts = [(sha, 0, st.st_size)]
            ent["parts"] = []
            with p.open("rb") as f:
                for h, off, n in parts:
                    if h in tensors:
                        ent["parts"].append(tensors[h])
                    else:
                        ent["parts"].append(["literal", h])
                        if h not in literals:
                            f.seek(off)
                            with z.open("objects/" + h, "w", force_zip64=True) as dst:
                                for b in chunks(f, n):
                                    dst.write(b)
                            literals.add(h)
        z.writestr(
            "inventory.json",
            json.dumps(
                {
                    "files": entries,
                    "dirs": [
                        str(p.relative_to(folder))
                        for p in folder.rglob("*")
                        if p.is_dir()
                    ],
                },
                separators=(",", ":"),
            ),
        )
    return sum(e["size"] for e in entries.values())


class Recovery:
    def __init__(self, work):
        self.work = work

    def packed(self, archive):
        dest = self.work / Path(archive).stem
        if not dest.exists():
            unpack(Path(archive), dest)
        return dest

    def rebuild(self, archive, dest):
        dest.mkdir()
        with ZipFile(archive) as z:
            m = json.loads(z.read("inventory.json"))
            for d in m["dirs"]:
                (dest / d).mkdir(parents=True, exist_ok=True)
            for name, e in m["files"].items():
                path = dest / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if "ref" in e:
                    kind, source, *member = e["ref"]
                    if kind == "zip":
                        with (
                            ZipFile(source) as origin,
                            origin.open(member[0]) as f,
                            path.open("xb") as out,
                        ):
                            shutil.copyfileobj(f, out, BLOCK)
                    else:
                        donor = (
                            Path(source)
                            if kind == "file"
                            else self.packed(source) / member[0]
                        )
                        subprocess.run(["cp", "-c", str(donor), str(path)], check=True)
                else:
                    with path.open("xb") as out:
                        for kind, *args in e["parts"]:
                            if kind == "literal":
                                with z.open("objects/" + args[0]) as f:
                                    shutil.copyfileobj(f, out, BLOCK)
                            else:
                                donor, off, n = args
                                with Path(donor).open("rb") as f:
                                    f.seek(off)
                                    for b in chunks(f, n):
                                        out.write(b)
                if path.stat().st_size != e["size"] or digest(path) != e["sha"]:
                    raise ValueError(f"Rebuilt contents differ: {path}")
                path.chmod(e["mode"])
                os.utime(path, ns=(e["mtime"], e["mtime"]))
        return m["files"]


def run(action, names):
    acquire()
    ledger = read(LEDGER) if LEDGER.exists() else {}
    if not names:
        raise ValueError("Choose at least one historical working directory")
    COLD.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=COLD) as tmp:
        work = Path(tmp)
        rec = Recovery(work)
        if action == "restore":
            for name in names:
                item = ledger[name]
                d = Path(name)
                archive = Path(item["archive"])
                if digest(archive) != item["sha256"]:
                    raise ValueError(archive)
                if d.exists():
                    raise FileExistsError(d)
                with TemporaryDirectory(dir=d.parent) as stage:
                    restored = Path(stage) / "export"
                    rec.rebuild(archive, restored)
                    restored.rename(d)
            return
        eligible = {str(d) for d in folders() if d.is_dir()}
        if set(names) - eligible:
            raise ValueError("Requested export is absent or protected")
        selected = [Path(n) for n in dict.fromkeys(names)]
        selected = [
            d
            for d in selected
            if sum(p.stat().st_size for p in inventory(d).values()) >= 20 * 2**20
        ]
        if not selected:
            return
        new = [d for d in selected if str(d) not in ledger]
        if new:
            sizes = {p.stat().st_size for d in new for p in inventory(d).values()}
            refs = catalog(sizes)
            donor = BASE / "model.safetensors"
            tensors = {
                h: ["tensor", str(donor), off, n] for h, off, n in segments(donor)
            }
        for d in selected:
            archive = COLD / ("--".join(d.parts) + ".zip")
            with TemporaryDirectory(dir=work) as td:
                prior = ledger.get(str(d))
                if prior:
                    if (
                        str(archive) != prior["archive"]
                        or digest(archive) != prior["sha256"]
                    ):
                        raise ValueError(f"Stored recovery data changed: {archive}")
                    draft = archive
                    total = prior["before_bytes"]
                else:
                    if archive.exists():
                        raise FileExistsError(archive)
                    draft = Path(td) / "archive.zip"
                    total = make_archive(d, draft, refs, tensors)
                    if draft.stat().st_size > total / 2:
                        print(
                            "Retaining", d, "due to locally unique contents", flush=True
                        )
                        continue
                files = rec.rebuild(draft, Path(td) / "restored")
                if set(inventory(d)) != set(files) or any(
                    digest(d / n) != v["sha"] for n, v in files.items()
                ):
                    raise ValueError(f"Source changed during verification: {d}")
                if not prior:
                    os.replace(draft, archive)
                ledger[str(d)] = {
                    "archive": str(archive),
                    "sha256": digest(archive),
                    "files": len(files),
                    "before_bytes": total,
                    "sidecar_bytes": archive.stat().st_size,
                }
                save(LEDGER, ledger)
                with TemporaryDirectory(dir=d.parent) as retired:
                    d.rename(Path(retired) / "original")
                print(
                    "Verified and retired", d, total, archive.stat().st_size, flush=True
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("retire", "restore"))
    p.add_argument("directories", nargs="+")
    a = p.parse_args()
    run(a.action, a.directories)
