"""Verify historical fit compatibility and exact training-data matching across seeds."""

import argparse
import ast
import hashlib
import importlib.util
import json
import random
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts import generalist_preference_fit as current
from scripts.generalist_material import DATA, OUT, ROOT, lines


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


def supervised(until):
    if until <= 0 or until % 96:
        raise ValueError("Expected a complete supervised checkpoint")
    corpus = DATA / "training.jsonl"
    sha = digest(corpus)
    rows = list(lines(corpus))[:until]
    if len(rows) != until:
        raise ValueError("Training horizon exceeds the source")
    provenance = {}
    inputs = {}
    expected_identity = None
    schedules = []
    for seed in (12031, 28019):
        order = list(range(until))
        rng = random.Random(seed)
        tokens = 0
        loss_sum = 0.0
        loss_curve = []
        for i in range(0, until, 96):
            block = order[i : i + 96]
            if seed != 12031:
                rng.shuffle(block)
                order[i : i + 96] = block
            path = OUT / "fit" / f"{seed}-{i + 96}.json"
            report = read(path)
            inputs[str(path)] = digest(path)
            identity = dict(report["identity"])
            if identity.pop("seed") != seed or identity["data"] != sha:
                raise ValueError(path)
            if expected_identity is None:
                expected_identity = identity
            if identity != expected_identity or len(report["records"]) != 48:
                raise ValueError("Ordinary fit identities or batch counts differ")
            block_loss = 0.0
            block_tokens = 0
            for j, rec in enumerate(report["records"]):
                pair = [rows[x] for x in block[j * 2 : j * 2 + 2]]
                if (
                    rec["start"] != i + j * 2
                    or rec["rows"] != [[r["family"], r["source_id"]] for r in pair]
                    or rec["tokens"] != sum(len(r["a"]) for r in pair)
                ):
                    raise ValueError(f"Fitted batch differs at {path}, index {j}")
                block_loss += rec["loss"] * rec["tokens"]
                block_tokens += rec["tokens"]
            tokens += block_tokens
            loss_sum += block_loss
            loss_curve.append(
                {
                    "examples": i + 96,
                    "tokens": block_tokens,
                    "online_nll_per_target": block_loss / block_tokens,
                }
            )
        schedules.append(order)
        provenance[str(seed)] = {
            "order_sha256": row_hash(order),
            "target_tokens": tokens,
            "online_nll_per_target": loss_sum / tokens,
            "training_blocks": loss_curve,
            "seconds": report["seconds"],
            "activated_gate": report["gate"],
            "manifest": report["manifest"],
        }
    positions = sum(x != y for x, y in zip(*schedules, strict=True))
    if not positions or sorted(schedules[0]) != sorted(schedules[1]):
        raise ValueError("Expected independently ordered, identical exposures")
    result = {
        "examples_per_seed": until,
        "optimizer_steps_per_seed": until // 2,
        "source_order_positions_changed": positions,
        "common_identity": expected_identity,
        "seeds": provenance,
        "fit_receipts": inputs,
        "scope": "Reconstruct per-seed data order from the immutable corpus, compare both row identities and the actual supervised token count of every recorded batch, and verify the same source positions enter both fits. No second-seed evaluation answers enter this audit.",
    }
    save(OUT / "replication" / f"supervised-{until}.json", result)
    print(
        until,
        positions,
        {
            seed: {k: v for k, v in value.items() if k != "training_blocks"}
            for seed, value in provenance.items()
        },
    )


def distilled(until):
    from safetensors import safe_open

    from scripts import generalist_distill as distill

    if until not in (1024, 4096, 8192):
        raise ValueError("Choose a released distillation horizon")
    data = distill.corpus()[:until]
    if len(data) != until:
        raise ValueError("Incomplete corpus")
    common = {
        "design": digest(distill.DESIGN),
        "data": digest(DATA / "distill.jsonl"),
        "algorithm": digest(Path(distill.__file__)),
        "runtime": digest(Path("loopqwen/generalist.py")),
    }
    packs = {}
    fits = {}
    order = {seed: [] for seed in (12031, 28019)}
    counts = Counter()
    totals = Counter()
    for offset in range(0, until, distill.PACK):
        teacher = DATA / "soft" / f"{offset:05}.safetensors"
        record = read(OUT / "soft" / f"{offset:05}.json")
        if any(record[k] != common[k] for k in ("design", "data")) or (
            record["offset"],
            record["sha256"],
            record["bytes"],
        ) != (offset, digest(teacher), teacher.stat().st_size):
            raise ValueError(teacher)
        block = data[offset : offset + distill.PACK]
        supervision = []
        with safe_open(teacher, framework="numpy") as tensors:
            expected = {
                f"{j}.{key}" for j in range(len(block)) for key in ("ids", "mass")
            }
            if set(tensors.keys()) != expected:
                raise ValueError("Missing or surplus teacher targets")
            for j, row in enumerate(block):
                hard, soft = distill.positions(row)
                for key in ("ids", "mass"):
                    if tensors.get_slice(f"{j}.{key}").get_shape() != [len(soft), 32]:
                        raise ValueError((teacher, j, key))
                counts[row["family"]] += 1
                totals["hard"] += len(hard)
                totals["teacher"] += len(soft)
                supervision.append((row["family"], len(hard), len(soft)))
        if sum(x[2] for x in supervision) != record["positions"]:
            raise ValueError("Teacher receipt position count differs")
        packs[str(offset)] = record["sha256"]
        for seed, fitted_order in order.items():
            path = OUT / "distill-fit" / f"{seed}-{offset + distill.PACK}.json"
            report = read(path)
            fits[str(path)] = digest(path)
            identity = report["identity"]
            expected_parent = read(distill.RELEASE / f"seed-{seed}-3072.json")["sha256"]
            if identity != dict(common, seed=seed, parent_sha=expected_parent):
                raise ValueError(f"Fit identity differs for {path}")
            indices = list(range(len(block)))
            if seed != 12031:
                random.Random(f"g2/{seed}/{offset}").shuffle(indices)
            for j, actual in zip(indices, report["records"], strict=True):
                if (
                    actual["row"] != offset + j
                    or tuple(
                        actual[k] for k in ("family", "positions", "teacher_positions")
                    )
                    != supervision[j]
                ):
                    raise ValueError((path, j))
                fitted_order.append(actual["row"])
    releases = {}
    for seed, fitted_order in order.items():
        base = distill.RELEASE / f"seed-{seed}-3072.safetensors"
        child = distill.RELEASE / f"distilled-{seed}-{until}.safetensors"
        release = read(child.with_suffix(".json"))
        fit = read(OUT / "distill-fit" / f"{seed}-{until}.json")
        if (digest(child), digest(base), fit["manifest"], fit["examples"]) != (
            release["sha256"],
            release["identity"]["parent_sha"],
            release["manifest"],
            until,
        ) or fit["identity"] != release["identity"]:
            raise ValueError("Released tensors do not match the fitted lineage")
        releases[str(seed)] = {
            "parent_sha256": digest(base),
            "release_sha256": release["sha256"],
            "manifest": release["manifest"],
            "optimizer_seconds": fit["seconds"],
            "gate": fit["gate"],
            "source_order_sha256": row_hash(fitted_order),
        }
    if (
        len({v["parent_sha256"] for v in releases.values()}) != 2
        or len({v["release_sha256"] for v in releases.values()}) != 2
    ):
        raise ValueError("Independent fit used duplicate parents or releases")
    changes = sum(a != b for a, b in zip(*order.values(), strict=True))
    if not changes:
        raise ValueError("Seed should permute source order")
    result = {
        "examples_per_fit": until,
        "targets_per_fit": dict(totals),
        "family_counts_per_fit": dict(counts),
        "distinct_source_ids_within_family": {
            f: len({str(r["source_id"]) for r in data if r["family"] == f})
            for f in sorted(counts)
        },
        "order_positions_changed": changes,
        "source_and_algorithm": common,
        "releases": releases,
        "fit_receipts": fits,
        "teacher_packs": packs,
        "scope": "Per-step join against corpus and recorded order. Reconstructed hard and soft target positions, verified shape and full byte digest of shared top-32 teacher tensors. The archived fit records count positions and identify the input row; they do not log individual gradients.",
    }
    save(OUT / "replication" / f"distilled-{until}.json", result)
    print(until, totals, changes, releases)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--supervised-examples", type=int)
    group.add_argument("--distilled-examples", type=int)
    args = cli.parse_args()
    if args.supervised_examples is not None:
        supervised(args.supervised_examples)
    elif args.distilled_examples is not None:
        distilled(args.distilled_examples)
    else:
        audit()
