"""Count the scaled study's retained files, hard links, APFS blocks and private extents."""

from collections import Counter, defaultdict
from pathlib import Path

from loopqwen.io import digest, read, save
from loopqwen.store import allocated_bytes, apfs_private_bytes
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_operand_data import ranked
from scripts.generalist_service_scale_data import TRAIN
from scripts.generalist_service_scale_fit import ARMS, FOLDER


def measure():
    result = FOLDER / "retained-storage.json"
    paths = {}

    def add(p, category):
        if p != result and p.is_file() and not p.is_symlink():
            paths.setdefault(p, category)

    for a in ARMS:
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
        (FOLDER, "study measurements"),
        (Path("outputs/generalist-service-scale"), "worker logs"),
    ):
        for p in root.rglob("*"):
            add(p, category)
    for root in (OUT, DATA):
        for p in root.rglob("*"):
            if not p.is_file() or not (
                any(a.removesuffix("-q8") in str(p) for a in ARMS)
                or "clearance-return" in p.parts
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
    for p in (
        TRAIN,
        DATA / "remaining-linked-school.json",
        DATA / "clearance-return.json",
    ):
        add(p, "training and intervention material")
    for pattern in (
        "*service-scale*",
        "scale-writing.*",
        "clearance-return.*",
        "long-service-portfolio.*",
    ):
        for p in ROOT.glob(pattern):
            add(p, "registrations and writing review")
    add(Path("paper/generalist/service-scale.pdf"), "manuscript figure")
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
            "registered_active_allowance": int(0.9 * 2**30),
            "categories": groups,
            "total": total,
            "path_and_digest_hash": ranked(manifest),
            "scope": "Live four releases and eight optimizer generations, scaled training material, worker logs, model outputs, scores, historical frontier recalculations, registrations and the scaled figure. Hard-linked inodes count once. Allocated file blocks can include shared extents multiple times. APFS private file bytes omit extents shared between files. The Git database, pre-existing upstream corpora, Base and training ancestors, store index, and separate checker and precision studies are outside this inventory. System-wide free-volume changes also include other processes.",
        },
    )
    print(total, flush=True)


if __name__ == "__main__":
    measure()
