"""Durable store: publication, generations, leases, cleanup and recovery."""

import json
import os
import shutil
import time

import pytest

from loopqwen.store import (
    SpaceError,
    Store,
    StoreError,
    inventory_tree,
    sha256_file,
)


@pytest.fixture()
def store(tmp_path):
    config = {
        "root": str(tmp_path / "store"),
        "working_soft_bytes": 10 * 2**20,
        "working_hard_bytes": 20 * 2**20,
        "free_space_trigger_bytes": 1,
        "worker_floor_bytes": 1,
    }
    value = Store(config=config)
    yield value
    value.close()


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_blob_manifest_ref_roundtrip(store, tmp_path):
    a = write(tmp_path / "weights.bin", "weights")
    b = write(tmp_path / "state.json", json.dumps({"step": 3}))
    sha_a = store.publish_blob(a, "generation", protected=True)
    sha_b = store.publish_blob(b, "generation", protected=True)
    manifest = store.publish_manifest(
        "lineages/demo/3",
        {"weights.bin": sha_a, "state.json": sha_b},
        meta={"step": 3, "previous_manifest": None},
        protected=True,
    )
    ref = store.set_ref("lineages/demo/latest", manifest)
    assert ref["manifest"] == manifest
    assert store.get_ref("lineages/demo/latest")["manifest"] == manifest
    assert store.verify(manifest)["ok"]
    destination = tmp_path / "out"
    receipt = store.materialize(manifest, destination)
    assert receipt["files"] == 2
    assert (destination / "weights.bin").read_text() == "weights"
    assert sha256_file(destination / "state.json") == sha_b
    assert store.read_manifest(manifest)["meta"]["step"] == 3


def test_generation_retention_and_rollback(store, tmp_path):
    lineage = "demo"
    manifests = []
    for step in (1, 2, 3):
        source = write(tmp_path / f"step{step}.json", json.dumps({"step": step}))
        store.publish_blob(source, "generation", protected=True)
        receipt = store.publish_generation(
            lineage,
            step,
            {"state.json": source},
            {"step": step, "buffer": [step]},
            keep=2,
        )
        manifests.append(receipt["manifest"])
    listed = store.generations(lineage)
    assert [item["manifest"] for item in listed] == [manifests[2], manifests[1]]
    assert len(store.find_manifest("generations/demo/1")) == 0

    # Corrupt the newest published blob, then require a fallback to generation two.
    newest = store.read_manifest(manifests[2])
    blob = store._blob_path(newest["files"]["state.json"])
    blob.write_text("corrupt")
    seen = []

    def validate(directory):
        payload = json.loads((directory / "state.json").read_text())
        seen.append(payload["step"])
        if payload["step"] != 2:
            raise ValueError("not the verified previous generation")
        return payload

    resumed = store.resume_generation(lineage, validate, tmp_path / "resume")
    assert resumed["rolled_back"] is True
    assert resumed["manifest"] == manifests[1]
    assert resumed["result"] == {"step": 2}
    events = [
        json.loads(line)
        for line in (store.root / "journal" / "events.jsonl").read_text().splitlines()
    ]
    assert any(item["kind"] == "resume" for item in events)


def test_lease_blocks_eviction(store, tmp_path):
    source = write(tmp_path / "cache.bin", "cache-bytes")
    sha = store.publish_blob(source, "cache", recipe="rebuild:cache")
    plan = store.cleanup_plan()
    assert sha in {item["sha"] for item in plan["candidates"]}
    with store.lease(shas=[sha], note="test"):
        leased_plan = store.cleanup_plan()
        assert sha not in {item["sha"] for item in leased_plan["candidates"]}
        receipt = store.cleanup_apply(plan)
        assert receipt["applied"] == []
        assert store._blob_path(sha).is_file()
    receipt = store.cleanup_apply(store.cleanup_plan())
    assert [item["sha"] for item in receipt["applied"]] == [sha]
    assert not store._blob_path(sha).exists()


def test_cleanup_recovery_restores_referenced_quarantine(store, tmp_path):
    source = write(tmp_path / "keep.bin", "keep")
    sha = store.publish_blob(source, "generation", protected=True)
    manifest = store.publish_manifest("demo", {"keep.bin": sha}, protected=True)
    store.set_ref("lineages/demo/latest", manifest)
    target = store.root / "quarantine" / f"{sha}.deadbeef"
    shutil.move(store._blob_path(sha), target)
    dropped = store.root / "quarantine" / ("f" * 64 + ".deadbeef")
    dropped.write_text("unreferenced")
    receipt = store.recover_cleanup()
    assert sha in receipt["restored"]
    assert store._blob_path(sha).read_text() == "keep"
    assert not dropped.exists()


def test_index_rebuild(store, tmp_path):
    source = write(tmp_path / "a.bin", "alpha")
    sha = store.publish_blob(source, "generation", protected=True)
    manifest = store.publish_manifest("demo", {"a.bin": sha}, protected=True)
    store.set_ref("lineages/demo/latest", manifest)
    store.close()
    (store.root / "index.sqlite").unlink()
    for suffix in ("-wal", "-shm"):
        with pytest.raises(FileNotFoundError):
            (store.root / f"index.sqlite{suffix}").unlink()
    reopened = Store(root=store.root, config=store.config)
    try:
        assert reopened.verify(manifest)["ok"]
        assert reopened.get_ref("lineages/demo/latest")["manifest"] == manifest
        assert reopened.find_manifest("demo") == [manifest]
    finally:
        reopened.close()


def test_import_tree_deduplicates(store, tmp_path):
    tree = tmp_path / "tree"
    write(tree / "one.txt", "one")
    write(tree / "nested" / "two.txt", "two")
    first = store.import_tree(tree, "imports/tree")
    second = store.import_tree(tree, "imports/tree")
    assert first["files"] == second["files"] == 2
    assert first["manifest"] == second["manifest"]
    assert store.verify(first["manifest"])["ok"]
    out = tmp_path / "restored"
    store.materialize(first["manifest"], out)
    assert (out / "nested" / "two.txt").read_text() == "two"


def test_preflight_requires_worker_floor(store, tmp_path):
    source = write(tmp_path / "big.bin", "x" * 4096)
    sha = store.publish_blob(source, "generation", protected=True)
    manifest = store.publish_manifest("demo", {"big.bin": sha}, protected=True)
    store.config["worker_floor_bytes"] = 2**60
    with pytest.raises(SpaceError):
        store.materialize(manifest, tmp_path / "out")


def test_startup_clears_only_abandoned_staging(store, tmp_path):
    leftover = store.root / "staging" / "half.blob"
    leftover.write_text("partial")
    os.utime(leftover, (time.time() - 7200, time.time() - 7200))
    fresh = store.root / "staging" / "live.blob"
    fresh.write_text("in progress")
    kept = write(tmp_path / "kept.bin", "kept")
    sha = store.publish_blob(kept, "generation", protected=True)
    store.close()
    reopened = Store(root=store.root, config=store.config)
    try:
        assert not leftover.exists()
        assert fresh.exists()
        assert reopened._blob_path(sha).exists()
    finally:
        reopened.close()


def test_cleanup_plan_refuses_unreconstructable(store, tmp_path):
    source = write(tmp_path / "unknown.bin", "unknown")
    sha = store.publish_blob(source, "working")
    plan = store.cleanup_plan()
    assert sha not in {item["sha"] for item in plan["candidates"]}
    assert any(item["sha"] == sha and "reconstruction" in item["reason"] for item in plan["blocked"])


def test_inventory_separates_measures(store, tmp_path):
    source = write(tmp_path / "a.bin", "abcdef")
    store.publish_blob(source, "generation", protected=True)
    receipt = store.inventory()
    assert receipt["logical_bytes"] >= 6
    assert receipt["allocated_bytes_unique_inode"] >= 6
    assert receipt["apfs_private_bytes"] is not None
    assert receipt["space"]["free"] > 0
    tree = inventory_tree(tmp_path)
    assert tree["logical_bytes"] >= 6
    assert tree["free_bytes"] > 0


def test_generation_reference_is_atomic(store, tmp_path):
    manifest_a = store.publish_manifest("demo", {}, meta={"v": 1}, protected=True)
    manifest_b = store.publish_manifest("demo", {}, meta={"v": 2}, protected=True)
    store.set_ref("lineages/demo/latest", manifest_a)
    with pytest.raises(StoreError):
        store.set_ref("lineages/demo/latest", manifest_b, expected=manifest_b)
    assert store.get_ref("lineages/demo/latest")["manifest"] == manifest_a
    store.set_ref("lineages/demo/latest", manifest_b, expected=manifest_a)
    assert store.get_ref("lineages/demo/latest")["manifest"] == manifest_b
    assert store.get_ref("lineages/demo/latest")["previous"] == manifest_a


def test_publish_rejects_missing_blob(store):
    with pytest.raises(StoreError):
        store.publish_manifest("demo", {"x": "0" * 64})
