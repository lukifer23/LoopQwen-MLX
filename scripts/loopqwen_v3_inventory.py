"""Record what is actually on disk before v3 downloads, materializes or trains.

The three storage measures are kept apart: logical bytes count file contents once per
name, allocated bytes count each inode once, APFS private allocation excludes shared
clone extents, and free space is the observed volume value. None of them is a deletion
forecast. Nothing is removed here.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from loopqwen.io import save
from loopqwen.store import Store, inventory_tree, load_config
from scripts.loopqwen_v3_common import (
    BASE,
    HISTORICAL_STORE,
    MODELS,
    REPORT,
    ROOT,
    STORE_CONFIG,
    STORE_ROOT,
)

OUT = REPORT / "storage"
MIN_SUBTREE = 50 * 2**20

# Prefix, class, protected, origin, restore or regeneration route.
RULES = (
    ("paper", "paper_sources_and_pdfs", True, "Published papers and their sources.",
     "Tracked in Git; paper/README.md rebuilds each PDF."),
    ("research/diagnostics", "registration_and_oracle", True, "Study registrations and decisions.",
     "Tracked in Git."),
    ("research/sources", "frozen_cohorts_and_sources", True, "Tokenized frozen cohorts.",
     "Rebuild from the recorded generator seed and manifest."),
    ("research/results", "compact_lineage_transport", True, "Lossless per-lineage transports.",
     "loopqwen.weight_transport unpack or the lineage restore script."),
    ("docs/measurements", "published_evidence", True, "Published receipts, grades and scores.",
     "Tracked in Git."),
    ("verifier", "portable_verifier", True, "Rust/WASM verifier and its checked-in module.",
     "(cd verifier && cargo build --release --target wasm32-unknown-unknown)"),
    ("exports/standalone-middle-576", "certified_base_and_v1_parent", True,
     "Certified BF16 Base release and the v1 parent bundle.",
     "scripts.middle_depth_portable restore --snapshot data/standalone-qwen-base"),
    ("exports/loopqwen-v21", "materialized_v21_export", False,
     "v2.1 standalone bundle materialized from a pinned store generation.",
     "scripts.loopqwen_v21_export mechanism/seed2141 --generation <sha> --name mechanism-k3"),
    ("exports/loopqwen-v2", "v2_terminal_standalone_pair", True,
     "v2 correction update 676 and the pinned Base inventory.",
     "scripts.loopqwen_v2_restore_check correction"),
    ("exports/middle-depth", "v1_middepth_standalone_pair", True, "Published v1 pair.",
     "scripts.middle_depth_portable restore"),
    ("exports/", "historical_release_transport", True, "Published release archives and field kits.",
     "loopqwen.weight_transport unpack or unzip; see docs/STORAGE.md"),
    ("checkpoints/loopqwen-v21", "v21_local_staging", False,
     "Disposable local staging copies of published v2.1 generations.",
     "The store is authoritative; scripts.loopqwen_store materialize restores any manifest."),
    ("checkpoints/", "historical_optimizer_generations", True,
     "Historical fitted optimizer generations.",
     "Lineage transport under research/results; review before any removal."),
    ("data/standalone-qwen-base", "pinned_official_snapshot", False,
     "Qwen3.5-0.8B-Base revision dc7cdfe2 official BF16 shards.",
     "hf download Qwen/Qwen3.5-0.8B-Base --revision dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"),
    ("data/", "generated_or_external_data", True, "Pinned corpora and generated panels.",
     "Rebuild from the recorded source manifest; review before any removal."),
    ("outputs/legacy-export-storage", "local_recovery_files", True,
     "Recovery files for retired historical exports.", "Keep with backups."),
    ("outputs/", "working_output", False, "Disposable working outputs.",
     "Regenerate with the producer that names the file."),
    ("loopqwen", "source", True, "Library code.", "Tracked in Git."),
    ("scripts", "source", True, "Study drivers.", "Tracked in Git."),
    ("tests", "source", True, "Test suite.", "Tracked in Git."),
)


def classify(relative):
    for prefix, kind, protected, origin, restore in RULES:
        if relative == prefix.rstrip("/") or relative.startswith(prefix):
            return kind, protected, origin, restore
    return "review_required", True, "Unclassified subtree.", "Review before any removal."


def subtree_receipt():
    """Each large top-level subtree, measured the same way, with a disposition."""
    rows = []
    for entry in sorted(ROOT.iterdir()):
        if not entry.is_dir() or entry.name in {".git", ".venv"}:
            continue
        tree = inventory_tree(entry)
        if tree["logical_bytes"] < MIN_SUBTREE:
            continue
        kind, protected, origin, restore = classify(entry.name)
        rows.append(
            {
                "path": entry.name,
                "class": kind,
                "protected": protected,
                "origin": origin,
                "restore": restore,
                "files": tree["files"],
                "logical_bytes": tree["logical_bytes"],
                "allocated_bytes": tree["allocated_bytes_unique_inode"],
                "apfs_private_bytes": tree["apfs_private_bytes"],
            }
        )
    return rows


def store_receipt(root):
    path = Path(root).expanduser()
    if not path.exists():
        return {"root": str(path), "exists": False}
    config = load_config() if path == HISTORICAL_STORE else None
    store = Store(path, config, create=False)
    try:
        body = store.inventory()
        leases = store.active_leases()
        pins = [
            {"name": row["name"], "manifest": row["manifest"]}
            for row in store.db.execute(
                "SELECT name, manifest FROM refs WHERE name LIKE 'pins/%' ORDER BY name"
            ).fetchall()
        ]
        refs = [
            {"name": row["name"], "manifest": row["manifest"]}
            for row in store.db.execute("SELECT name, manifest FROM refs ORDER BY name")
        ]
        by_kind = [
            dict(row)
            for row in store.db.execute(
                "SELECT kind, COUNT(*) files, SUM(bytes) bytes FROM blobs"
                " GROUP BY kind ORDER BY bytes DESC"
            ).fetchall()
        ]
        journal = store._path("journal", "events.jsonl")
        tail = []
        if journal.is_file():
            with open(journal) as stream:
                lines = stream.readlines()[-5:]
            tail = [json.loads(line)["kind"] for line in lines if line.strip()]
        return {
            "root": str(path),
            "exists": True,
            "inventory": body,
            "leases": leases,
            "pins": pins,
            "refs": refs,
            "by_kind": by_kind,
            "journal_tail": tail,
        }
    finally:
        store.close()


def process_receipt():
    listing = subprocess.run(
        ["ps", "-Ao", "pid,etime,command"], capture_output=True, text=True, check=False
    ).stdout.splitlines()
    watch = ("loopqwen", "scripts.loopqwen", "mlx", "middle_depth")
    active = [
        line for line in listing[1:]
        if any(token in line for token in watch) and "ps -Ao" not in line
    ]
    locks = {}
    for name in (
        "~/Library/Caches/LoopQwen/gpu-worker.lock",
        "~/Library/Application Support/LoopQwen/gpu-worker.lock",
    ):
        path = Path(name).expanduser()
        locks[str(path)] = path.read_text() if path.is_file() else None
    return {"python_or_mlx_processes": active, "leases": locks}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    checkout = inventory_tree(ROOT)
    receipt = {
        "schema": 1,
        "as_of": checkout["as_of"],
        "interpretation": checkout["interpretation"],
        "checkout": checkout,
        "checkout_by_subtree": subtree_receipt(),
        "base": {
            "path": str(BASE),
            "present": BASE.is_dir(),
            "bytes": inventory_tree(MODELS / "base")["logical_bytes"] if BASE.is_dir() else 0,
        },
        "historical_store": store_receipt(HISTORICAL_STORE),
        "v3_store": store_receipt(STORE_ROOT),
        "processes": process_receipt(),
        "caps": {
            "working_soft_bytes": 16 * 2**30,
            "working_hard_bytes": 24 * 2**30,
            "free_space_trigger_bytes": 32 * 2**30,
            "worker_floor_bytes": 24 * 2**30,
        },
    }
    if not STORE_CONFIG.exists():
        receipt["v3_store"]["config"] = "not configured yet"
    save(OUT / "inventory.json", receipt)
    print(
        json.dumps(
            {
                "checkout_logical_gib": round(checkout["logical_bytes"] / 2**30, 2),
                "checkout_private_gib": round((checkout["apfs_private_bytes"] or 0) / 2**30, 2),
                "free_gib": round(checkout["free_bytes"] / 2**30, 2),
                "historical_store_exists": receipt["historical_store"]["exists"],
                "pins": len(receipt["historical_store"].get("pins", [])),
                "leases": len(receipt["historical_store"].get("leases", [])),
                "active_processes": len(receipt["processes"]["python_or_mlx_processes"]),
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    os.umask(0o022)
    main()
