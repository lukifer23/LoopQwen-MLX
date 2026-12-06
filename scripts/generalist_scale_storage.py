"""Count the scaled study's retained files, hard links, APFS blocks and private extents."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from loopqwen.io import digest, read, save
from loopqwen.store import allocated_bytes, apfs_private_bytes
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_operand_data import ranked
from scripts.generalist_service_scale_data import TRAIN
from scripts.generalist_service_scale_fit import ARMS, FOLDER


def measure(modulation=False):
    arms, folder = ARMS, FOLDER
    allowance = int(0.9 * 2**30)
    material = (
        TRAIN,
        DATA / "remaining-linked-school.json",
        DATA / "clearance-return.json",
    )
    patterns = (
        "*service-scale*",
        "scale-writing.*",
        "clearance-return.*",
        "long-service-portfolio.*",
    )
    if modulation:
        from scripts.generalist_modulation_fit import ARMS as MODULATED
        from scripts.generalist_modulation_fit import DEST

        arms, folder, allowance = MODULATED, DEST, 128 * 2**20
        material = ()
        patterns = ("rank-modulation.*", "modulation-writing.*")
    result = folder / "retained-storage.json"
    paths = {}

    def add(p, category):
        if p != result and p.is_file() and not p.is_symlink():
            paths.setdefault(p, category)

    for a in arms:
        tag = a.removesuffix("-q8")
        manifest = OUT / "storage" / (tag + ".json")
        for r in read(manifest)["files"]:
            p = Path(r["path"])
            if not p.is_file() or p.stat().st_size != r["logical"]:
                raise ValueError(
                    ("Missing or resized retained optimizer or release", p)
                )
            add(p, "released parameters and optimizer files")
    for root, category in (
        (folder, "study measurements"),
        (Path("outputs") / ("generalist-" + folder.name), "worker logs"),
    ):
        for p in root.rglob("*"):
            add(p, category)
    for root in (OUT, DATA):
        for p in root.rglob("*"):
            if {"service-retry", "service-precision", "service-verifier"}.intersection(
                p.parts
            ):
                continue
            if not p.is_file() or not (
                any(a.removesuffix("-q8") in str(p) for a in arms)
                or (not modulation and "clearance-return" in p.parts)
            ):
                continue
            if "generation" in p.parts:
                category = (
                    "calculator-derived native records"
                    if "-calculator" in p.parts[p.parts.index("generation") + 2]
                    else "original native records"
                )
            else:
                category = "derived scoring and calibration files"
            add(p, category)
    for p in material:
        add(p, "training and intervention material")
    for pattern in patterns:
        for p in ROOT.glob(pattern):
            add(p, "registrations and writing review")
    add(Path("paper/generalist") / (folder.name + ".pdf"), "manuscript figure")
    groups = defaultdict(Counter)
    seen = set()
    manifest = []
    for p, category in sorted(paths.items()):
        st = p.stat()
        key = st.st_dev, st.st_ino
        g = groups[category]
        g["paths"] += 1
        g["logical_path_bytes"] += st.st_size
        manifest.append((str(p), digest(p)))
        if key in seen:
            continue
        seen.add(key)
        private = apfs_private_bytes(p)
        if private is None:
            raise ValueError(("APFS private allocation unavailable", p))
        g.update(
            inodes=1,
            logical_inode_bytes=st.st_size,
            allocated_file_blocks=allocated_bytes(p),
            apfs_private=private,
        )
    total = sum(groups.values(), Counter())
    save(
        result,
        {
            "registered_active_allowance": allowance,
            "categories": groups,
            "total": total,
            "path_and_digest_hash": ranked(manifest),
            "scope": "Live releases and optimizer generations, newly generated material, worker logs, model outputs, scoring, registrations and study figures. Hard-linked inodes count once. Allocated file blocks can include shared extents multiple times. APFS private file bytes omit shared extents. Git, pre-existing training data, Base, ancestors, the shared store index and separate checker and precision studies are outside this incremental inventory.",
        },
    )
    print(total, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--modulation", action="store_true")
    measure(**vars(cli.parse_args()))
