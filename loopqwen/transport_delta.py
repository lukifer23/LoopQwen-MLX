"""Preserve exact historical ZIP bytes by sharing compressed member payloads."""

import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .io import digest

ANCHOR = "tool-language-packed-04.lqzip"
ANCHOR_SHA = "6e55c93c4280f63e90f5e5d2379b92e026f13626d6306c7851297ec5cd5c80e3"
TARGETS = {
    "tool-language-01.lqzip": (
        1544018439,
        "f41c6ea3ed45bc66937dc5f18e8ef9a28d3d98d5968e18cbc04d7d63063dc8a6",
    ),
    "tool-language-packed-03.lqzip": (
        1544032264,
        "02ddce5dee22cd193829a430f5d51af5b460a61394f1572bd0d3cb5334ba38ce",
    ),
}
BLOCK = 1 << 20


def chunks(file, amount):
    while amount:
        data = file.read(min(BLOCK, amount))
        if not data:
            raise ValueError("Short ZIP payload")
        amount -= len(data)
        yield data


def payloads(path):
    with ZipFile(path) as archive, path.open("rb") as src:
        if len(set(archive.namelist())) != len(archive.infolist()):
            raise ValueError("Ambiguous ZIP members")
        for item in sorted(archive.infolist(), key=lambda i: i.header_offset):
            src.seek(item.header_offset)
            header = src.read(30)
            if header[:4] != b"PK\x03\x04":
                raise ValueError("Expected ZIP local header")
            name, extra = struct.unpack_from("<HH", header, 26)
            yield (
                (item.filename, item.CRC, item.compress_type, item.compress_size),
                src.tell() + name + extra,
            )


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Checksum mismatch: {path}")


def build(target):
    size, expected = TARGETS[target.name]
    anchor = target.with_name(ANCHOR)
    verify(anchor, ANCHOR_SHA)
    verify(target, expected)
    out = target.with_suffix(".lqdelta")
    if out.exists():
        raise FileExistsError(out)
    index = dict(payloads(anchor))
    plan = []
    cursor = 0
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        packed = Path(tmp) / out.name
        with ZipFile(packed, "x", compression=ZIP_DEFLATED, compresslevel=1) as z:
            with (
                target.open("rb") as src,
                anchor.open("rb") as reference,
                z.open("literal", "w", force_zip64=True) as literal,
            ):

                def save_literal(end):
                    nonlocal cursor
                    if end > cursor:
                        src.seek(cursor)
                        for chunk in chunks(src, end - cursor):
                            literal.write(chunk)
                        plan.append([None, end - cursor])
                        cursor = end

                for key, start in payloads(target):
                    n = key[3]
                    if not n or key not in index:
                        continue
                    off = index[key]
                    src.seek(start)
                    reference.seek(off)
                    if not all(
                        reference.read(len(chunk)) == chunk for chunk in chunks(src, n)
                    ):
                        continue
                    save_literal(start)
                    plan.append([off, n])
                    cursor = start + n
                save_literal(size)
            z.writestr(
                ZipInfo("layout.json"),
                json.dumps(
                    dict(version=1, target=expected, anchor=ANCHOR_SHA, segments=plan),
                    separators=(",", ":"),
                ),
                compress_type=ZIP_DEFLATED,
                compresslevel=1,
            )
        os.link(packed, out)
    return out


def restore(missing, output):
    size, expected = TARGETS[missing.name]
    if output.exists():
        verify(output, expected)
        return
    base = missing.with_name(ANCHOR)
    verify(base, ANCHOR_SHA)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=output.parent) as tmp,
        ZipFile(missing.with_suffix(".lqdelta")) as delta,
    ):
        path = Path(tmp) / "transport"
        plan = json.loads(delta.read("layout.json"))
        if (plan["version"], plan["anchor"], plan["target"]) != (
            1,
            ANCHOR_SHA,
            expected,
        ):
            raise ValueError("Different transport lineage")
        h = hashlib.sha256()
        total = 0
        with (
            base.open("rb") as src,
            delta.open("literal") as literal,
            path.open("xb") as out,
        ):
            for off, n in plan["segments"]:
                if type(n) is not int or n <= 0 or total + n > size:
                    raise ValueError("Invalid transport span length")
                stream = literal
                if off is not None:
                    if type(off) is not int or off < 0 or off + n > src.seek(0, 2):
                        raise ValueError("Invalid anchor span")
                    src.seek(off)
                    stream = src
                for chunk in chunks(stream, n):
                    out.write(chunk)
                    h.update(chunk)
                total += n
            if total != size or h.hexdigest() != expected or literal.read(1):
                raise ValueError(
                    "Reconstructed transport differs from its released bytes"
                )
            out.flush()
            os.fsync(out.fileno())
        try:
            os.link(path, output)
        except FileExistsError:
            verify(output, expected)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "restore"))
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional destination for the exact reconstructed archive",
    )
    args = parser.parse_args()
    if args.archive.name not in TARGETS:
        parser.error("Expected a registered historical transport filename")
    if args.action == "restore":
        restore(args.archive, args.output or args.archive)
    elif args.output:
        parser.error("--output applies only to restore")
    else:
        build(args.archive)
