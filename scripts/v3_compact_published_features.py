"""Compact the historical V3 cache after proving row equality and independent restoration."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from loopqwen.io import digest, read, save
from loopqwen.store import apfs_private_bytes
from loopqwen.v3.feature_storage import NAMES, pack, sidecar
from loopqwen.v3.features import Cache

ROOT = Path("checkpoints/loopqwen-v3/features")
REPORT = Path("docs/measurements/generalist/storage/v3-highword-features.json")
PENDING = Path("outputs/generalist-operand/v3-feature-preflight.json")


def sizes(paths):
    return {
        p.name: {
            "bytes": p.stat().st_size,
            "blocks": p.stat().st_blocks * 512,
            "private": apfs_private_bytes(p),
            "sha256": digest(p),
        }
        for p in paths
    }


def packed_view(temp, g):
    (temp / g.name).mkdir(parents=True)
    shutil.copy2(ROOT / "CURRENT.json", temp / "CURRENT.json")
    for name in ("manifest.json", "index.json"):
        shutil.copy2(g / name, temp / g.name / name)
    for name in NAMES:
        p = sidecar(g / name)
        os.link(p, temp / g.name / p.name)


def compare(root, g):
    dense, compact = Cache(ROOT, verify_digest=True), Cache(root, verify_digest=True)
    if compact.rows != dense.rows or compact.meta != dense.meta:
        raise ValueError("Changed feature index")
    samples = {"raw": [], "packed": []}
    rng = np.random.default_rng(73417)
    for i in rng.permutation(len(dense.rows)):
        r = dense.rows[i]
        for field, pos, n in (
            ("evidence", "ev_start", "ev_len"),
            ("targets", "tgt_start", "tgt_len"),
        ):
            span = slice(r[pos], r[pos] + r[n])
            views = {}
            for label, cache in (
                (("raw", dense), ("packed", compact))
                if i % 2
                else (("packed", compact), ("raw", dense))
            ):
                start = time.perf_counter_ns()
                views[label] = getattr(cache, field)[span]
                samples[label].append((time.perf_counter_ns() - start) / 1000.0)
            if not np.array_equal(views["raw"].view("u4"), views["packed"].view("u4")):
                raise ValueError((r["key"], field))
    keys = [dense.rows[i]["key"] for i in (0, len(dense) // 2, len(dense) - 1)]
    with mx.stream(mx.cpu):
        a, b = dense.batch(keys), compact.batch(keys)
        for k, v in a.items():
            if isinstance(v, (mx.array, np.ndarray)):
                left, right = np.asarray(v), np.asarray(b[k])
                if left.dtype != right.dtype or not np.array_equal(left, right):
                    raise ValueError(k)
            elif v != b[k]:
                raise ValueError(k)
    return {
        "sources": len(dense),
        "verified_feature_slices": len(dense) * 2,
        "normal_padded_batch": keys,
        "alternating_random_pread_us_median_p95": {
            k: np.quantile(v, [0.5, 0.95]).tolist() for k, v in samples.items()
        },
    }


def audit():
    current = read(ROOT / "CURRENT.json")
    g = ROOT / current["generation"]
    manifest = g / "manifest.json"
    if digest(manifest) != current["manifest_sha256"]:
        raise ValueError("Published generation changed")
    files = [g / n for n in NAMES]
    if REPORT.exists():
        proof = read(REPORT)
        if proof["generation"] != current or proof["packed"] != sizes(
            [sidecar(p) for p in files]
        ):
            raise ValueError("Archived cleanup receipt differs")
        Cache(ROOT, verify_digest=True)
        print("Verified completed feature cleanup", flush=True)
        return
    if PENDING.exists():
        interim = read(PENDING)
        if interim["generation"] != current:
            raise ValueError("Interrupted cleanup refers to different generation")
    else:
        if not all(p.is_file() and p.stat().st_nlink == 1 for p in files):
            raise ValueError("Need two independent published original files")
        prior = sizes(files)
        start = time.monotonic()
        free = shutil.disk_usage(ROOT).free
        pack(ROOT, expected=current)
        packed = sizes([sidecar(p) for p in files])
        if (
            sum(v["blocks"] for v in packed.values())
            >= sum(v["blocks"] for v in prior.values()) * 0.65
        ):
            raise ValueError("Insufficient physical reduction")
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            t = Path(tmp)
            packed_view(t, g)
            comparison = compare(t, g)
        interim = {
            "generation": current,
            "source": prior,
            "packed": packed,
            "rows": comparison,
            "pack_and_compare_seconds": time.monotonic() - start,
            "volume_free_before": free,
            "volume_free_staged": shutil.disk_usage(ROOT).free,
        }
        save(PENDING, interim)
    pack(ROOT, retire=True, expected=current)
    free = shutil.disk_usage(ROOT).free
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        dst = Path(tmp) / "restored"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "loopqwen.v3.feature_storage",
                "restore",
                str(ROOT),
                "--destination",
                str(dst),
            ],
            check=True,
            capture_output=True,
        )
        if (dst / "CURRENT.json").read_bytes() != (ROOT / "CURRENT.json").read_bytes():
            raise ValueError("Restored pointer differs")
        got = {name: digest(dst / g.name / name) for name in read(manifest)["files"]}
        if got != {name: v["sha256"] for name, v in read(manifest)["files"].items()}:
            raise ValueError("Restored generation bytes differ")
        Cache(dst, verify_digest=True)
        free_restore = shutil.disk_usage(ROOT).free
    Cache(ROOT, verify_digest=True)
    interim.update(
        restored_files=got,
        restore_and_verify_seconds=time.monotonic() - start,
        volume_free_after_retirement=free,
        volume_free_during_restore=free_restore,
        volume_free_after_audit=shutil.disk_usage(ROOT).free,
        private_bytes_recovered=sum(v["private"] for v in interim["source"].values())
        - sum(v["private"] for v in interim["packed"].values()),
        scope="Original float32 streams had zero low halfwords throughout. Same CURRENT, index and manifest hashes, all original bits reconstructed. Timing covers alternating reads of both cached arrays for every key; operating-system volume free space also reflects other processes.",
    )
    save(REPORT, interim)
    print(
        json.dumps(
            {
                k: interim[k]
                for k in (
                    "private_bytes_recovered",
                    "pack_and_compare_seconds",
                    "restore_and_verify_seconds",
                    "rows",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    audit()
