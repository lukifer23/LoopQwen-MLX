"""Account for the actual native generations, likelihood rows, fit attempts and releases."""

from collections import Counter
from pathlib import Path
from stat import S_ISREG

from loopqwen.io import digest, read, save
from loopqwen.store import apfs_private_bytes
from scripts import generalist_publisher_contract as contract
from scripts.generalist_audio_work_order import FOLDER as AUDIO
from scripts.generalist_filing_campaign import ARMS, FOLDER, PARENT
from scripts.generalist_filing_dose import ARM as DOSE
from scripts.generalist_fit import BUDGET, RELEASE
from scripts.generalist_material import OUT
from scripts.generalist_prose_repair import ARM as REPAIR
from scripts.generalist_publisher_service import PRACTICAL, SCALAR, SCALAR_ARMS, SPLIT


def main():
    raw = {}

    def add(arm, split, protocol, expected):
        folder = OUT / "generation" / split / protocol / "batch-8" / arm
        batches = [read(p) for p in sorted(folder.glob("*.json"))]
        rows = [r for b in batches for r in b["rows"]]
        if (
            len(rows) != expected
            or len({r["id"] for r in rows}) != expected
            or str(folder) in raw
        ):
            raise ValueError(folder)
        raw[str(folder)] = {
            "requests": len(rows),
            "capped": sum(r["capped"] for r in rows),
            "batch_seconds": sum(b["batch_seconds"] for b in batches),
        }

    for arm in (*ARMS, REPAIR):
        for split, n in (
            ("development", 224),
            ("calculator-exhibits", 256),
            ("calculator-tatqa", 208),
            ("report-context", 288),
        ):
            add(arm, split, "thinking", n)
    for arm in ARMS:
        add(arm, "development", "thinking-long", 224)
    for arm in PRACTICAL:
        add(arm, SPLIT, "native-direct", 128)
    for arm in SCALAR_ARMS:
        add(arm, SCALAR, "native-direct", 128)
    add(PARENT, SPLIT, "native-direct", 128)
    add(PARENT, SCALAR, "thinking", 128)
    for arm in contract.ARMS:
        add(arm, contract.SPLIT, "native-direct", 128)
    standalone = {}
    for arm in ARMS:
        audio = AUDIO / (arm + ".json")
        installed = FOLDER / "installed" / (arm + ".json")
        standalone[str(audio)] = len(read(audio)["replies"])
        standalone[str(installed)] = sum(
            len(v["answers"]) for v in read(installed)["results"].values()
        )
    for arm in (PARENT, "strong-q4"):
        demo = OUT / contract.SPLIT / "installed" / (arm + ".json")
        standalone[str(demo)] = sum(
            len(v["answers"]) for v in read(demo)["results"].values()
        )
    if sum(standalone.values()) != 36:
        raise ValueError("Incomplete installed requests")
    retention = {}
    for arm in (*ARMS, DOSE, REPAIR):
        path = OUT / "retention" / (arm + ".json")
        r = read(path)
        if len(r["rows"]) != 390:
            raise ValueError(path)
        retention[arm] = {"rows": len(r["rows"]), "sha256": digest(path)}
    stages, ledger = Counter(), {}
    for path in (OUT / "charges").glob("*.json"):
        r = read(path)
        stages[r["stage"]] += r["seconds"]
        g = r.get("budget_group") or ""
        if g.startswith(
            ("generalist-filing-", "generalist-prose-repair-", "generalist-publisher-")
        ):
            if r["status"] == "running":
                raise ValueError("Unsettled native worker")
            ledger[str(path)] = {
                k: r[k] for k in ("job", "budget_group", "stage", "seconds", "status")
            }
    spend = Counter()
    for r in ledger.values():
        spend[r["stage"]] += r["seconds"]
    releases = {}
    for arm in (*ARMS, DOSE, REPAIR):
        tag = arm.removesuffix("-q8")
        delta = RELEASE / (tag + ".safetensors")
        receipt = {"tensor_bytes": delta.stat().st_size, "sha256": digest(delta)}
        if read(delta.with_suffix(".json"))["sha256"] != receipt["sha256"]:
            raise ValueError(delta)
        if arm != DOSE:
            receipt["live_private_bytes"] = read(OUT / "storage" / (tag + ".json"))[
                "totals"
            ]["apfs_private"]
            receipt["optimizer_steps"] = [
                x["optimizer_step"]
                for x in read(OUT / "verified-resume" / (tag + ".json"))["generations"]
            ]
        releases[arm] = receipt
    installed = Path("outputs/generalist-contract")
    inode_counts = Counter()
    paths = {}
    for p in installed.rglob("*"):
        stat = p.lstat()
        if S_ISREG(stat.st_mode):
            ino = (stat.st_dev, stat.st_ino)
            inode_counts[ino] += 1
            paths[ino] = (p, stat)
    private = 0
    for ino, (p, stat) in paths.items():
        if stat.st_nlink == inode_counts[ino]:
            size = apfs_private_bytes(p)
            if size is None:
                raise ValueError("Private APFS storage unavailable")
            private += size
    save(
        FOLDER / "execution.json",
        {
            "raw_batches": raw,
            "installed": standalone,
            "retention": retention,
            "new_free_generations": sum(v["requests"] for v in raw.values())
            + sum(standalone.values()),
            "worker_seconds": spend,
            "charges": ledger,
            "ledger_remaining_at_close": {k: BUDGET[k] - v for k, v in stages.items()},
            "releases": releases,
            "installed_regular_files": {
                "directory": str(installed),
                "inodes": len(paths),
                "logical": sum(s.st_size for p, s in paths.values()),
                "allocated": sum(s.st_blocks * 512 for p, s in paths.values()),
                "apfs_private_without_external_hardlinks": private,
                "scope": "Regular file inodes only. Excludes directory metadata and shared dependencies linked outside the installation.",
            },
            "midpoint_cpu_assembly_seconds": read(
                OUT / "weight-average" / (DOSE.removesuffix("-q8") + ".json")
            )["assembly_seconds"],
            "scope": "New filing fits, half-strength serving derivative, prose repair, practical instruction comparisons and trained-reader prompt crossings. Native costs include bounded failed attempts. CPU analysis and clean rescoring are separate.",
        },
    )


if __name__ == "__main__":
    main()
