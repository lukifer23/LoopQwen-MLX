"""Verify historical fit compatibility and exact training-data matching across seeds."""

import ast
import hashlib
import importlib.util
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts import generalist_preference_fit as current
from scripts.generalist_material import OUT, ROOT


def row_hash(row):
    data = json.dumps(row, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def audit():
    migration = read(ROOT / "preference-schedule-migration.json")
    path = Path(current.__file__).resolve()
    original = subprocess.check_output(
        ["git", "show", migration["original_commit"] + ":scripts/" + path.name]
    )
    if (
        hashlib.sha256(original).hexdigest() != migration["original_algorithm"]
        or digest(path) != migration["validated_algorithm"]
    ):
        raise ValueError("Implementation differs from the registered migration")

    def unchanged(body):
        return [
            ast.dump(node)
            for node in ast.parse(body).body
            if getattr(node, "name", None) != "schedule"
        ]

    if unchanged(original) != unchanged(path.read_bytes()):
        raise ValueError("Preference objective, optimization or reference code changed")

    parent = "distilled-12031-4096"
    miner = parent + "-q8"
    with tempfile.TemporaryDirectory() as tmp:
        prior_path = Path(tmp) / path.name
        prior_path.write_bytes(original)
        spec = importlib.util.spec_from_file_location("historical_fit", prior_path)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        baseline, original_identity = old.schedule(parent, miner, 12031)
        mismatched, _ = old.schedule(parent, miner, 28019)
    primary, identity = current.schedule(parent, miner, 12031)
    replica, replica_identity = current.schedule(parent, miner, 28019)
    if primary != baseline or identity != original_identity:
        raise ValueError("Old first-seed rows, order or identity changed")
    if replica_identity["algorithm"] != digest(path):
        raise ValueError("Replica provenance differs from its implementation")

    def fingerprints(rows):
        return [(kind, row_hash(row)) for kind, row in rows]

    first = fingerprints(primary)
    second = fingerprints(replica)
    previous = fingerprints(mismatched)
    packs = []
    for i in range(0, len(first), current.PACK):
        left, right = (s[i : i + current.PACK] for s in (first, second))
        if Counter(left) != Counter(right) or left == right:
            raise ValueError(f"Unmatched targets or unchanged order at {i}")
        packs.append(
            {
                "start": i,
                "rows": len(left),
                "permuted_positions": sum(
                    a != b for a, b in zip(left, right, strict=True)
                ),
            }
        )
    costs = {}
    for n in (512, 2048, 4096):
        costs[n] = {}
        for kind in ("public", "mined", "anchor"):
            left, right = (
                Counter(h for k, h in rows[:n] if k == kind)
                for rows in (first, previous)
            )
            costs[n][kind] = (left - right).total()
    # Join against every optimizer step actually observed at the initial horizon.
    fitted = []
    for file in (OUT / "preference-fit").glob("12031-*.json"):
        report = read(file)
        if report["identity"] != identity:
            raise ValueError(f"Archived first-seed identity differs at {file}")
        for record in report["records"]:
            i = record["step"] - 1
            kind, row = primary[i]
            if (kind, row["id"]) != (record["kind"], record["id"]):
                raise ValueError(f"Fitted example differs at update {i + 1}")
            fitted.append(i)
    if sorted(fitted) != list(range(len(fitted))) or len(fitted) < 2048:
        raise ValueError("Missing original optimizer receipts")
    out = {
        "inputs": migration,
        "historical_primary_schedule_sha256": row_hash(first),
        "replica_schedule_sha256": row_hash(second),
        "historical_replica_schedule_sha256": row_hash(previous),
        "fitted_original_updates_verified": len(fitted),
        "old_replica_unmatched_exposures": costs,
        "exactly_matched_blocks": packs,
        "coverage": "Fingerprints include all token IDs, both preference alternatives, repeated occurrences and original anchor index. The training and reference functions are AST-identical. The second seed uses its own independently trained distilled parent and its own reference likelihoods.",
    }
    save(OUT / "replication-schedule.json", out)
    print(len(packs), len(first), len(fitted), costs)


if __name__ == "__main__":
    audit()
