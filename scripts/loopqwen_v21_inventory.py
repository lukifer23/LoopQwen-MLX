"""Classify large checkout artifacts and record their provenance and restore routes.

The receipt separates logical bytes, unique-inode allocation and APFS private
allocation. Nothing is deleted here. Unclassified material is marked
``review_required`` and excluded from automatic cleanup.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from loopqwen.io import save
from loopqwen.store import inventory_tree

ROOT = Path.cwd()
OUT = Path("docs/measurements/loopqwen-v21/storage")
MIN_BYTES = 100 * 2**20

# Prefix, class, protected, origin, restore or regeneration.
RULES = (
    ("exports/standalone-middle-576", "pinned_base_and_v1_parent", True,
     "Certified standalone release 05 built from Qwen3.5-0.8B-Base revision dc7dfe2e.",
     "scripts.middle_depth_portable restore --snapshot data/standalone-qwen-base"),
    ("exports/loopqwen-v2", "v2_terminal_standalone_pair", True,
     "Built from v2 correction update 676 and the pinned Base inventory.",
     "scripts.loopqwen_v2_restore_check correction then scripts.loopqwen_v2_export"),
    ("exports/middle-depth", "v1_middepth_standalone_pair", True,
     "Published v1 four-layer standalone pair.",
     "scripts.middle_depth_portable restore"),
    ("exports/", "historical_release_transport", True,
     "Published release archives, field kits and lossless transports.",
     "loopqwen.weight_transport unpack or unzip; see docs/STORAGE.md"),
    ("checkpoints/loopqwen-v2", "v2_fitted_optimizer_generations", True,
     "Two v2 fits, newest two generations each.",
     "research/results/loopqwen-v2/*.zip via scripts.loopqwen_v2_retain restore"),
    ("checkpoints/research", "historical_fitted_generations", True,
     "Historical research fits recorded under research/results.",
     "Restore from research/results/<lineage> transport; see docs/STORAGE.md"),
    ("checkpoints/middle-depth", "middepth_fitted_generations", True,
     "v1 middle-depth fits.",
     "research/results/middle-depth-576 transport"),
    ("checkpoints/middle-read", "middleread_fitted_generations", True,
     "Middle-read 84-update fit.",
     "research/results/middle-read-0084 transport"),
    ("checkpoints/phase", "historical_phase_fit", True,
     "Published phase fit checkpoints.",
     "research/results/<phase lineage> transport"),
    ("checkpoints/", "historical_checkpoint", True,
     "Historical optimizer generations.",
     "Lineage transport under research/results; review before any removal"),
    ("data/standalone-qwen-base", "pinned_official_snapshot", False,
     "Qwen/Qwen3.5-0.8B-Base revision dc7dfe2e, official BF16 shards.",
     "hf download Qwen/Qwen3.5-0.8B-Base --revision dc7dfe2e"),
    ("data/research_external", "external_corpus", True,
     "Pinned upstream research corpora.",
     "scripts.loopqwen_restore_download or the upstream release URL"),
    ("data/loopqwen-v2", "generated_panels_and_sealed_vault", True,
     "Deterministic v2 panel and sealed compilation.",
     "scripts.loopqwen_v2_sources, _panel, _seal (sealed vault is never reconstructed publicly)"),
    ("data/", "generated_or_external_data", True,
     "Tokenized pilots, external corpora or generated panels.",
     "Rebuild from the recorded source manifest; review before any removal"),
    ("outputs/legacy-export-storage", "local_recovery_files", True,
     "Recovery files for retired historical exports.",
     "Keep with backups; see measurements/loopqwen-v2/storage/legacy-exports.json"),
    ("outputs/", "working_output", False,
     "Disposable working outputs.",
     "Regenerate with the producer that names this file"),
    ("research", "research_evidence", True,
     "Registrations, sources, results and diagnostics for every study.",
     "Tracked in Git; transports restore model generations"),
    ("research/results", "compact_lineage_transport", True,
     "Lossless per-lineage research transports.",
     "loopqwen.weight_transport unpack or the lineage restore script"),
    ("research/sources", "tokenized_source_manifest", True,
     "Tokenized training streams and their source hashes.",
     "Rebuild from the recorded source receipts"),
    ("research/diagnostics", "registration_and_oracle", True,
     "Prospective registrations, oracles and manifests.",
     "Tracked in Git; never regenerated silently"),
    ("docs/measurements", "measurement_receipt", True,
     "Settled measurement receipts.",
     "Tracked in Git"),
    ("docs/", "documentation", True, "Project documentation.", "Tracked in Git"),
    ("paper/", "paper", True, "Published and draft papers.", "Tracked in Git"),
    ("adapters", "historical_adapter", True, "Historical fitted adapters.",
     "Lineage transport under research/results"),
    (".venv", "python_environment", False, "Locked virtual environment.",
     "uv sync --locked --group data --group dev"),
    (".git", "git_history", True, "Repository history and tags.",
     "Remote or local Git; never delete"),
    ("loopqwen/", "code", False, "Project source.", "Tracked in Git"),
    ("scripts/", "code", False, "Project scripts.", "Tracked in Git"),
    ("tests/", "code", False, "Project tests.", "Tracked in Git"),
    ("configs/", "code", False, "Project configuration.", "Tracked in Git"),
    ("experiments/", "code", False, "Frozen experiment registrations.", "Tracked in Git"),
)


def classify(path):
    rel = str(path.relative_to(ROOT))
    for prefix, kind, protected, origin, restore in RULES:
        if rel == prefix.rstrip("/") or rel.startswith(prefix):
            return {
                "class": kind,
                "protected": protected,
                "origin": origin,
                "restore": restore,
            }
    return {
        "class": "unclassified",
        "protected": True,
        "origin": "Unknown provenance",
        "restore": "review_required",
    }


def measure(path):
    logical = 0
    files = 0
    for root, _, names in os.walk(path):
        for name in names:
            target = Path(root) / name
            try:
                st = target.lstat()
            except OSError:
                continue
            if st.st_mode & 61440 != 32768:
                continue
            files += 1
            logical += st.st_size
    return files, logical


def children(path):
    values = []
    for child in sorted(path.iterdir()):
        if not child.is_dir():
            continue
        files, logical = measure(child)
        if logical >= MIN_BYTES:
            values.append(
                {
                    "path": str(child.relative_to(ROOT)),
                    "files": files,
                    "logical_bytes": logical,
                    **classify(child),
                }
            )
    return values


def main():
    tree = inventory_tree(ROOT, include_private=True)
    artifacts = []
    for child in sorted(ROOT.iterdir()):
        if child.name in {".git"}:
            continue
        if not child.is_dir():
            continue
        files, logical = measure(child)
        if logical < MIN_BYTES:
            continue
        artifacts.append(
            {
                "path": child.name,
                "files": files,
                "logical_bytes": logical,
                "allocated_bytes": sum(
                    p.lstat().st_blocks * 512
                    for p in child.rglob("*")
                    if p.is_file() and not p.is_symlink()
                ),
                "apfs_private_bytes": tree["top_level_apfs_private"].get(child.name),
                **classify(child),
                "children": children(child),
            }
        )
    receipt = {
        "as_of": tree["as_of"],
        "checkout": {
            key: tree[key]
            for key in (
                "logical_bytes",
                "allocated_bytes_unique_inode",
                "apfs_private_bytes",
                "free_bytes",
                "volume_total_bytes",
            )
        },
        "method": tree["interpretation"],
        "minimum_reported_bytes": MIN_BYTES,
        "artifacts": artifacts,
        "unclassified": [
            item["path"]
            for item in artifacts
            if item["class"] == "unclassified"
            or any(c["class"] == "unclassified" for c in item["children"])
        ],
        "policy": (
            "Unclassified material is protected and excluded from automatic cleanup. "
            "Directories classified as protected evidence stay outside disposable quotas."
        ),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "provenance.json", receipt)
    lines = [
        "# v2.1 checkout provenance",
        "",
        (
            f"Measured {receipt['as_of']}. Logical **{tree['logical_bytes']/2**30:.2f} GiB**, "
            f"unique-inode allocation **{tree['allocated_bytes_unique_inode']/2**30:.2f} GiB**, "
            f"APFS private **{tree['apfs_private_bytes']/2**30:.2f} GiB**, "
            f"free **{tree['free_bytes']/2**30:.2f} GiB**."
        ),
        "",
        "| Path | Class | Protected | Logical GiB | Private GiB | Restore or regenerate |",
        "|---|---|---:|---:|---:|---|",
    ]
    for item in artifacts:
        private = (
            f"{item['apfs_private_bytes']/2**30:.2f}"
            if item["apfs_private_bytes"] is not None
            else "n/a"
        )
        lines.append(
            f"| `{item['path']}` | {item['class']} | {'yes' if item['protected'] else 'no'} "
            f"| {item['logical_bytes']/2**30:.2f} | {private} | {item['restore']} |"
        )
    lines += [
        "",
        "Unclassified paths requiring review: "
        + (", ".join(f"`{p}`" for p in receipt["unclassified"]) or "none"),
        "",
    ]
    (OUT / "provenance.md").write_text("\n".join(lines))
    print(json.dumps({"artifacts": len(artifacts), "unclassified": receipt["unclassified"]}))


if __name__ == "__main__":
    main()
