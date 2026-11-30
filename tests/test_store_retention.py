"""Generation retention: release retired tensors only after every safety check."""

import json

import pytest

from loopqwen.store import Store, StoreError, publish_due


@pytest.fixture()
def store(tmp_path):
    config = {
        "root": str(tmp_path / "store"),
        "working_soft_bytes": 10 * 2**20,
        "working_hard_bytes": 20 * 2**20,
        "free_space_trigger_bytes": 1,
        "worker_floor_bytes": 1,
        "generations_per_lineage": 2,
    }
    value = Store(config=config)
    yield value
    value.close()


def publish(store, tmp_path, lineage, step, content=None):
    source = tmp_path / f"{lineage.replace('/', '-')}-{step}.json"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(json.dumps({"step": step, "content": content or step}))
    return store.publish_generation(
        lineage, step, {"state.json": source}, {"step": step, "lineage": lineage}, keep=2
    )["manifest"]


def test_publish_due_is_bounded():
    assert publish_due(16, cadence=16)
    assert not publish_due(17, cadence=16)
    assert publish_due(17, cadence=16, boundary=True)


def test_rotation_releases_retired_tensors(store, tmp_path):
    lineage = "demo"
    first = publish(store, tmp_path, lineage, 1)
    retired = store.read_manifest(first)["files"]["state.json"]
    manifests = [first]
    for step in (2, 3, 4):
        manifests.append(publish(store, tmp_path, lineage, step))
    assert store.blob_info(retired) is None
    assert not store._blob_path(retired).exists()
    listed = [item["manifest"] for item in store.generations(lineage)]
    assert listed == [manifests[3], manifests[2]]
    assert store.verify(manifests[3])["ok"]
    events = [
        json.loads(line)
        for line in (store.root / "journal" / "events.jsonl").read_text().splitlines()
    ]
    assert any(item["kind"] == "generation_released" for item in events)


def test_pinned_generation_survives_rotation(store, tmp_path):
    lineage = "pinned"
    first = store.publish_generation(
        lineage,
        1,
        {"state.json": _file(tmp_path, lineage, 1)},
        {"step": 1, "lineage": lineage},
        keep=2,
        pin="milestone",
    )["manifest"]
    for step in (2, 3, 4):
        publish(store, tmp_path, lineage, step)
    assert store.get_ref("pins/milestone")["manifest"] == first
    blob = store.read_manifest(first)["files"]["state.json"]
    assert store._blob_path(blob).exists()
    assert store.verify(first)["ok"]


def test_shared_content_is_kept(store, tmp_path):
    shared = "identical-bytes"
    first = publish(store, tmp_path, "alpha", 1, content=shared)
    blob = store.read_manifest(first)["files"]["state.json"]
    publish(store, tmp_path, "alpha", 2, content="alpha-2")
    publish(store, tmp_path, "alpha", 3, content="alpha-3")
    # The shared blob is still listed by the beta lineage manifest.
    source = tmp_path / "beta-1.json"
    source.write_text(json.dumps({"step": 1, "content": shared}))
    beta = store.publish_generation(
        "beta", 1, {"state.json": source}, {"step": 1, "lineage": "beta"}, keep=2
    )["manifest"]
    assert store.read_manifest(beta)["files"]["state.json"] == blob
    assert store._blob_path(blob).exists()
    assert store.verify(beta)["ok"]


def test_lease_blocks_release_until_released(store, tmp_path):
    lineage = "leased"
    first = publish(store, tmp_path, lineage, 1)
    body = store.read_manifest(first)
    with store.lease(manifests=[first], note="reader"):
        publish(store, tmp_path, lineage, 2)
        # The reader holds a lease on generation one, so it is still present.
        receipt = store.retire_generation_files(
            first, body["files"], reason="explicit test"
        )
        assert receipt["released"] == []
        assert {item["reason"] for item in receipt["blocked"]} <= {"leased"}
    but = body["files"]["state.json"]
    assert store._blob_path(but).exists()


def test_corruption_fallback_after_rotation(store, tmp_path):
    lineage = "rollback"
    manifests = [publish(store, tmp_path, lineage, step) for step in (1, 2, 3)]
    newest = store.read_manifest(manifests[2])
    store._blob_path(newest["files"]["state.json"]).write_text("corrupt")

    seen = []

    def validate(directory):
        payload = json.loads((directory / "state.json").read_text())
        seen.append(payload["step"])
        if payload["step"] != 2:
            raise ValueError("expected the previous verified generation")
        return payload

    resumed = store.resume_generation(lineage, validate, tmp_path / "resume")
    assert resumed["rolled_back"] is True
    assert resumed["result"]["step"] == 2


def test_index_rebuild_after_rotation(store, tmp_path):
    lineage = "rebuild"
    manifests = [publish(store, tmp_path, lineage, step) for step in (1, 2, 3)]
    before = [item["manifest"] for item in store.generations(lineage)]
    store.rebuild_index()
    after = [item["manifest"] for item in store.generations(lineage)]
    assert after == before == [manifests[2], manifests[1]]
    assert store.get_ref(f"lineages/{lineage}/latest")["manifest"] == manifests[2]
    assert not store._manifest_path("generations/rebuild/1", manifests[0]).exists()


def test_legacy_stranded_blobs_are_reported_then_reclaimed(store, tmp_path):
    """Reproduce the historical failure: manifests dropped, tensors still protected."""
    lineage = "legacy"
    manifests = []
    for step in (1, 2, 3, 4):
        source = tmp_path / f"legacy-{step}.json"
        source.write_text(json.dumps({"step": step, "lineage": lineage}))
        manifests.append(
            store.publish_generation(
                lineage, step, {"state.json": source},
                {"step": step, "lineage": lineage}, keep=99,
            )["manifest"]
        )
    # The old writer deleted the manifest rows and files but kept the tensors.
    stranded = []
    for manifest in manifests[:2]:
        body = store.read_manifest(manifest)
        stranded.append(body["files"]["state.json"])
        store.db.execute("DELETE FROM manifests WHERE sha=?", (manifest,))
        store.db.execute("DELETE FROM manifest_files WHERE manifest=?", (manifest,))
        store.db.commit()
        store._manifest_path(body["name"], manifest).unlink(missing_ok=True)
    store.db.execute("UPDATE blobs SET protected=1 WHERE kind='generation'")
    store.db.commit()

    plan = store.retention_plan()
    assert not set(plan["candidates"]) & set(stranded)
    legacy = {item["sha"] for item in plan["legacy_protected"]}
    assert set(stranded) <= legacy
    assert plan["legacy_protected_bytes"] > 0

    store.db.execute("UPDATE blobs SET protected=0 WHERE kind='generation'")
    store.db.commit()
    plan = store.retention_plan()
    planned = {item["sha"] for item in plan["candidates"]}
    assert set(stranded) <= planned
    receipt = store.retention_apply(plan)
    applied = {item["sha"] for item in receipt["applied"]}
    assert set(stranded) <= applied
    for sha in stranded:
        assert not store._blob_path(sha).exists()
        assert store.blob_info(sha) is None
    # The two live generations are untouched.
    assert store.verify(manifests[2])["ok"]
    assert store.verify(manifests[3])["ok"]


def _legacy_store(store, tmp_path, lineage="legacy", steps=(1, 2, 3, 4), orphaned=2):
    """A store whose first generations lost their manifests but kept protection."""
    manifests = []
    for step in steps:
        source = _file(tmp_path, lineage, step)
        manifests.append(
            store.publish_generation(
                lineage,
                step,
                {"state.json": source},
                {"step": step, "lineage": lineage},
                keep=99,
            )["manifest"]
        )
    stranded = []
    for manifest in manifests[:orphaned]:
        body = store.read_manifest(manifest)
        stranded.append(body["files"]["state.json"])
        store.db.execute("DELETE FROM manifests WHERE sha=?", (manifest,))
        store.db.execute("DELETE FROM manifest_files WHERE manifest=?", (manifest,))
        store.db.commit()
        store._manifest_path(body["name"], manifest).unlink(missing_ok=True)
    store.db.execute("UPDATE blobs SET protected=1 WHERE kind='generation'")
    store.db.commit()
    return manifests, stranded


def test_reclassify_clears_only_proven_legacy_orphans(store, tmp_path):
    manifests, stranded = _legacy_store(store, tmp_path)
    plan = store.retention_plan()
    assert plan["legacy_protected_orphans"] == len(stranded)
    assert plan["candidates"] == []

    receipt = store.retention_reclassify(plan)
    assert receipt["protocol"] == "retention-reclassify-1"
    assert receipt["cleared"] == len(stranded)
    proof = {item["sha"]: item for item in receipt["proof"]}
    assert set(stranded) <= set(proof)
    for sha in stranded:
        item = proof[sha]
        assert item["reachable"] is False
        assert item["leased"] is False
        assert item["listed_by_manifest"] is False
        assert item["protected_before"] is True
        assert item["lineage"] == "legacy"
        assert item["retained_manifests"]
    assert "legacy" in receipt["lineages"]

    replanned = store.retention_plan()
    assert replanned["legacy_protected_orphans"] == 0
    applied = {item["sha"] for item in replanned["candidates"]}
    assert set(stranded) <= applied
    result = store.retention_apply(replanned)
    assert set(stranded) <= {item["sha"] for item in result["applied"]}
    for sha in stranded:
        assert not store._blob_path(sha).exists()
        assert store.blob_info(sha) is None
    assert store.verify(manifests[2])["ok"]
    assert store.verify(manifests[3])["ok"]
    journal = store._path("journal", "events.jsonl").read_text()
    assert "retention_reclassify" in journal


def test_reclassify_refuses_a_drifted_plan(store, tmp_path):
    _, stranded = _legacy_store(store, tmp_path)
    plan = store.retention_plan()
    # A reference appearing after the dry run must refuse the whole operation.
    body = store.read_manifest(store.get_ref("lineages/legacy/latest")["manifest"])
    with store._lock:
        store.db.execute(
            "INSERT OR REPLACE INTO manifest_files(manifest, path, sha) VALUES(?,?,?)",
            ("pinned-legacy", "state.json", stranded[0]),
        )
        store.db.commit()
    with pytest.raises(StoreError, match="drifted"):
        store.retention_reclassify(plan)
    # Nothing was cleared: the drifted blob is still protected.
    assert store.blob_info(stranded[0])["protected"] == 1
    assert body["files"]


def test_reclassify_refuses_a_damaged_retained_generation(store, tmp_path):
    manifests, _ = _legacy_store(store, tmp_path)
    plan = store.retention_plan()
    target = store.read_manifest(manifests[2])["files"]["state.json"]
    store._blob_path(target).write_bytes(b"{}")
    with pytest.raises(StoreError, match="does not verify"):
        store.retention_reclassify(plan)
    assert store.retention_plan()["legacy_protected_orphans"] == plan["legacy_protected_orphans"]


def test_retention_refuses_a_lineage_below_the_keep_floor(store, tmp_path):
    lineage = "thin"
    first = store.publish_generation(
        lineage,
        1,
        {"state.json": _file(tmp_path, lineage, 1)},
        {"step": 1, "lineage": lineage},
        keep=99,
    )["manifest"]
    orphan = store.read_manifest(first)["files"]["state.json"]
    store.publish_generation(
        lineage,
        2,
        {"state.json": _file(tmp_path, lineage, 2)},
        {"step": 2, "lineage": lineage},
        keep=99,
    )
    store.db.execute("DELETE FROM manifests WHERE sha=?", (first,))
    store.db.execute("DELETE FROM manifest_files WHERE manifest=?", (first,))
    store.db.commit()
    plan = store.retention_plan(keep=3)
    assert plan["candidates"] == []
    reasons = {item["sha"]: item["reason"] for item in plan["blocked"]}
    assert "retains 1 of 3" in reasons[orphan]


def _file(tmp_path, lineage, step):
    source = tmp_path / f"{lineage.replace('/', '-')}-{step}.json"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(json.dumps({"step": step, "lineage": lineage}))
    return source
