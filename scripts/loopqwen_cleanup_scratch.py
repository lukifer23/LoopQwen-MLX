"""Release certified document histories, derived prelude tensors and redundant working exports."""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from loopqwen.io import digest, read, save
from loopqwen.worker import acquire
from scripts.middle_depth_retention import WORK, recipe

REPORT = Path("docs/measurements/loopqwen-v2/storage/scratch-eviction.json")


def inventory(folder):
    if folder.is_symlink():
        raise ValueError(folder)
    entries = list(folder.rglob("*"))
    if any(p.is_symlink() or not (p.is_file() or p.is_dir()) for p in entries):
        raise ValueError(folder)
    return {str(p.relative_to(folder)): p for p in entries if p.is_file()}


def checked(folder, expected):
    files = inventory(folder)
    if files.keys() != expected.keys():
        raise ValueError(f"Unexpected inventory in {folder}")
    for name, p in files.items():
        if digest(p) != expected[name]:
            raise ValueError(p)
    return sum(p.stat().st_size for p in files.values())


def prefixes():
    for manifest in sorted((WORK / "documents").glob("*/prefix.json")):
        folder = manifest.parent
        receipt = recipe(folder)
        if not receipt.exists():
            continue
        r = read(receipt)
        if (
            not r.get("complete")
            or not r.get("command")
            or r["identity"] != folder.name
        ):
            continue
        tensors = {
            t["file"]: t["sha256"]
            for g in read(manifest)["groups"]
            for t in g["states"]
        }
        if tensors != r["states"]:
            raise ValueError(receipt)
        size = checked(folder, {**tensors, "prefix.json": digest(manifest)})
        yield (
            folder,
            {
                "bytes": size,
                "recipe": str(receipt),
                "recipe_sha256": digest(receipt),
                "manifest": digest(manifest),
            },
        )


def prelude():
    folder = WORK / "features"
    if not folder.exists():
        return
    files = inventory(folder)
    refs = sorted((folder / "inputs").glob("*.json"))
    expected = {}
    for p in refs:
        r = read(p)
        blob = folder / "objects" / (r["sha256"] + ".safetensors")
        if blob.stat().st_size != r["bytes"]:
            raise ValueError(blob)
        expected[str(blob.relative_to(folder))] = r["sha256"]
        expected[str(p.relative_to(folder))] = digest(p)
    if set(expected) != files.keys() or not refs:
        raise ValueError("Unknown prelude material")
    size = checked(folder, expected)
    yield (
        folder,
        {
            "bytes": size,
            "references": len(refs),
            "objects": len(files) - len(refs),
            "rebuild": "scripts.middle_depth_fit.feature computes missing tensors from the pinned prelude and original input IDs.",
        },
    )


def old_v2_exports():
    from scripts.loopqwen_v2_common import REPORT as study
    from scripts.loopqwen_v2_export import DEST, QUAL, export

    first = Path(read(study / "screen-fit.json")["checkpoint"])
    for name, tag, checkpoint, depth in (
        ("qualification", "qualification-k2", QUAL, 2),
        ("qualification-k1", "qualification-k1", QUAL, 1),
        ("screen-k1", "dev-k1", first, 1),
        ("screen-k2", "dev-k2", first, 2),
    ):
        folder = DEST / name
        if not folder.exists():
            continue
        manifest = study / "exports" / (tag + ".json")
        expected = read(manifest)
        size = checked(folder, expected["files"])
        with TemporaryDirectory(dir=DEST) as tmp:
            if export(checkpoint, Path(tmp) / "replay", depth) != expected:
                raise ValueError(f"Fresh export differs from {folder}")
        yield (
            folder,
            {
                "bytes": size,
                "manifest": str(manifest),
                "checkpoint": str(checkpoint),
                "passes": depth,
                "tag": tag,
            },
        )


def packed_exports():
    from loopqwen.weight_transport import unpack

    for tag in ("tool-language-packed-03", "tool-language-packed-04"):
        folder = Path("exports") / tag
        if not folder.exists():
            continue
        archive = folder.with_suffix(".lqzip")
        with zipfile.ZipFile(archive) as z:
            expected = json.loads(z.read("manifest.json"))["files"]
        # Finder metadata is disposable. All model and runtime files must match.
        finder = folder / ".DS_Store"
        live = dict(expected)
        if finder.is_file():
            live[finder.name] = digest(finder)
        size = checked(folder, live)
        with TemporaryDirectory(dir=folder.parent) as tmp:
            rebuilt = Path(tmp) / "bundle"
            unpack(archive, rebuilt)
            checked(rebuilt, expected)
        yield (
            folder,
            {
                "bytes": size,
                "archive": str(archive),
                "sha256": digest(archive),
                "checked_files": len(expected),
            },
        )


def duplicate_transport():
    target = Path("exports/tool-language-packed-05.lqzip")
    if not target.exists():
        return
    kit = Path("exports/loopqwen-field-kit-01.zip")
    member = "model/" + target.name
    with zipfile.ZipFile(kit) as z, z.open(member) as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if digest(target) != sha:
        raise ValueError("Standalone archive differs from the field kit")
    yield (
        target,
        {
            "bytes": target.stat().st_size,
            "container": str(kit),
            "member": member,
            "sha256": sha,
        },
    )


def run(apply):
    acquire()
    receipts = read(REPORT) if REPORT.exists() else {}
    for group in (
        prefixes,
        prelude,
        old_v2_exports,
        packed_exports,
        duplicate_transport,
    ):
        for path, info in group():
            print(path, info["bytes"], flush=True)
            if apply:
                receipts[str(path)] = info
                save(REPORT, receipts)
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    run(parser.parse_args().apply)
