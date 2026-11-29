"""Qualify the v2.1 store with real imports, restores, crash faults and backups."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from loopqwen.io import read, save
from loopqwen.store import Store, load_config, sha256_file

ROOT = Path.cwd()
OUT = Path("docs/measurements/loopqwen-v21/storage")
CORE = (
    ("exports/loopqwen-v2", "imports/exports/loopqwen-v2", "export"),
    ("exports/standalone-middle-576", "imports/exports/standalone-middle-576", "export"),
    ("research/results/loopqwen-v2", "imports/research/results/loopqwen-v2", "transport"),
)
ARCHIVE = Path("exports/tool-language-packed-04.lqzip")
ARCHIVE_NAME = "imports/exports/tool-language-packed-04.lqzip"


def open_store():
    config = load_config()
    return Store(config["root"], config)


def receipt(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / name, value)
    print(name, json.dumps(value)[:300], flush=True)
    return value


def checkout_inventory():
    from loopqwen.store import inventory_tree

    return inventory_tree(ROOT, include_private=True)


def cmd_import_core():
    store = open_store()
    before = {
        "checkout": checkout_inventory(),
        "store": store.inventory(include_private=True),
        "free": store.space()["free"],
    }
    imports = {}
    for source, name, kind in CORE:
        imports[name] = store.import_tree(source, name, kind=kind)
        imports[name]["source"] = source
    sha = store.publish_blob(ARCHIVE, "transport", protected=True,
                             recipe=f"upstream:{ARCHIVE}")
    manifest = store.publish_manifest(
        ARCHIVE_NAME,
        {ARCHIVE.name: sha},
        meta={"source": str(ARCHIVE), "kind": "transport"},
        protected=True,
    )
    imports[ARCHIVE_NAME] = {"manifest": manifest, "files": 1, "source": str(ARCHIVE)}
    store.set_ref("imports/latest", manifest)
    after = {
        "checkout": checkout_inventory(),
        "store": store.inventory(include_private=True),
        "free": store.space()["free"],
    }
    unique = len(
        {
            value
            for name in imports
            for value in store.read_manifest(imports[name]["manifest"])["files"].values()
        }
    )
    return receipt(
        "import-core.json",
        {
            "imports": imports,
            "distinct_blobs": unique,
            "before": before,
            "after": after,
            "free_delta_bytes": after["free"] - before["free"],
            "checkout_logical_delta": after["checkout"]["logical_bytes"]
            - before["checkout"]["logical_bytes"],
            "store_logical_delta": after["store"]["logical_bytes"]
            - before["store"]["logical_bytes"],
            "store_private_delta": after["store"]["apfs_private_bytes"]
            - before["store"]["apfs_private_bytes"],
            "note": (
                "APFS clones share blocks with the checkout. Store logical bytes rise by "
                "the imported contents; private allocation and free space show what was "
                "actually consumed."
            ),
        },
    )


def cmd_restore_check():
    store = open_store()
    results = {}
    for source, name, _ in CORE:
        manifest = store.find_manifest(name)
        if not manifest:
            raise SystemExit("Import first: " + name)
        manifest = manifest[0]
        body = store.read_manifest(manifest)
        destination = store.root / "working" / "restore-check" / name.replace("/", "__")
        if destination.exists():
            shutil.rmtree(destination)
        with store.lease(manifests=[manifest], note="restore-check"):
            preflight = store.preflight(destination.parent, store.missing_bytes(manifest, destination))
            materialized = store.materialize(manifest, destination, verify=True)
            matches = {
                rel: sha256_file(destination / rel) == sha
                for rel, sha in body["files"].items()
            }
            results[name] = {
                "manifest": manifest,
                "files": len(matches),
                "all_match": all(matches.values()),
                "preflight": preflight,
                "materialized": materialized,
            }
            shutil.rmtree(destination)
    passed = all(item["all_match"] for item in results.values())
    receipt("restore-check.json", {"passed": passed, "artifacts": results})
    if not passed:
        raise SystemExit("Restore check failed")
    return results


def run_child(code, *, timeout=300):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return {
        "returncode": result.returncode,
        "stdout": result.stdout[-4000:],
        "stderr": result.stderr[-4000:],
    }


def cmd_faults():
    store = open_store()
    faults = {}

    # 1. Killed staged write: the blob is staged and synced but never published.
    import uuid
    token = uuid.uuid4().hex.encode()
    payload = ROOT / "outputs" / f"v21-fault-payload-{token.decode()}.bin"
    payload.parent.mkdir(parents=True, exist_ok=True)
    payload.write_bytes(b"staged-fault-" + token + b"-" * 65536)
    sha = sha256_file(payload)
    code = f"""
import os
from pathlib import Path
from loopqwen.store import Store, load_config
config = load_config()
store = Store(config["root"], config)
store._fault = "staged"
store.publish_blob(Path({str(payload)!r}), "cache", recipe="fault:staged")
"""
    killed = run_child(code)
    staged = list((store.root / "staging").iterdir())
    faults["staged_write"] = {
        "child": killed,
        "blob_published": store._blob_path(sha).exists(),
        "staged_files": [p.name for p in staged],
        "staging_recovery": store.clear_staging(force=True),
        "staging_after": [p.name for p in (store.root / "staging").iterdir()],
    }
    republished = store.publish_blob(payload, "cache", recipe="fault:staged:retry")
    faults["staged_write"]["retry_published"] = republished == sha
    store.publish_manifest("faults/staged", {payload.name: sha}, protected=True)

    # 2. Corrupt the newest generation, fall back to the previous and replay the update.
    lineage = "qualification/faults-" + str(int(time.time() * 1000))
    token = uuid.uuid4().hex
    states = [
        json.dumps({"step": 1, "rng": token + "a"}).encode(),
        json.dumps({"step": 2, "rng": token + "b"}).encode(),
    ]
    manifests = []
    for index, body in enumerate(states, start=1):
        path = ROOT / "outputs" / f"v21-fault-generation-{index}.json"
        path.write_bytes(body)
        receipt_gen = store.publish_generation(
            lineage,
            index,
            {"state.json": path},
            {"step": index, "seed": 2141},
            keep=2,
        )
        manifests.append(receipt_gen["manifest"])
    newest = store.read_manifest(manifests[-1])
    store._blob_path(newest["files"]["state.json"]).write_bytes(b"corrupt")
    seen = []

    def validate(directory):
        body = json.loads((directory / "state.json").read_text())
        seen.append(body["step"])
        if body["step"] != 1:
            raise ValueError("corrupt generation")
        return body

    resume_dir = store.root / "working" / ("fault-resume-" + str(int(time.time() * 1000)))
    resumed = store.resume_generation(lineage, validate, resume_dir)
    replayed = states[1]
    replay_path = ROOT / "outputs" / "v21-fault-replay.json"
    replay_path.write_bytes(replayed)
    replayed_sha = store.publish_blob(replay_path, "generation", protected=True)
    store.read_manifest(resumed["manifest"])
    faults["corrupt_generation"] = {
        "published": manifests,
        "resumed": resumed["manifest"],
        "rolled_back": resumed["rolled_back"],
        "validated_steps": seen,
        "rollback_record": store.record_rollback(
            lineage,
            manifests[-1],
            resumed["manifest"],
            replayed=replayed_sha,
            reason="corrupt newest blob",
        ),
        "replay_matches_intended_step": replayed_sha == newest["files"]["state.json"],
    }

    # 3. A crash between quarantine rename and unlink, then startup recovery.
    fault_blob = ROOT / "outputs" / "v21-fault-cleanup.bin"
    fault_blob.write_bytes(b"cleanup-fault")
    cleanup_sha = store.publish_blob(fault_blob, "cache", recipe="fault:cleanup")
    plan = store.cleanup_plan()
    plan = {
        **plan,
        "candidates": [c for c in plan["candidates"] if c["sha"] == cleanup_sha],
    }
    plan_path = ROOT / "outputs" / "v21-fault-cleanup-plan.json"
    save(plan_path, plan)
    code = f"""
from loopqwen.store import Store, load_config
from pathlib import Path
import json
config = load_config()
store = Store(config["root"], config)
store._fault = "cleanup"
store.cleanup_apply(json.loads(Path({str(plan_path)!r}).read_text()))
"""
    killed_cleanup = run_child(code)
    quarantined = [
        p.name for p in (store.root / "quarantine").iterdir() if p.name.startswith(cleanup_sha)
    ]
    recovered_cleanup = store.recover_cleanup()
    faults["interrupted_cleanup"] = {
        "child": killed_cleanup,
        "quarantined": quarantined,
        "blob_present_during_crash": store._blob_path(cleanup_sha).exists(),
        "recovery": recovered_cleanup,
        "quarantine_after": [
            p.name for p in (store.root / "quarantine").iterdir()
        ],
        "cleanup_blob_row_removed": store.blob_info(cleanup_sha) is None,
    }

    # 4. Eviction while a real reader process holds a lease.
    lease_blob = ROOT / "outputs" / "v21-fault-lease.bin"
    lease_blob.write_bytes(b"lease-fault")
    lease_sha = store.publish_blob(lease_blob, "cache", recipe="fault:lease")
    lease_manifest = store.publish_manifest(
        "faults/lease", {lease_blob.name: lease_sha}, protected=False
    )
    plan = store.cleanup_plan()
    plan = {**plan, "candidates": [c for c in plan["candidates"] if c["sha"] == lease_sha]}
    assert plan["candidates"], "Lease probe must be a cleanup candidate before leasing"
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    child = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "scripts.loopqwen_store",
            "--root",
            str(store.root),
            "lease-check",
            "--manifest",
            lease_manifest,
            "--seconds",
            "8",
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )
    first = child.stdout.readline()
    refused = store.cleanup_apply(plan)
    held = {
        "lease_line": first.strip(),
        "blob_present": store._blob_path(lease_sha).exists(),
        "applied": refused["applied"],
    }
    child.wait(timeout=30)
    after = store.cleanup_apply({**plan, "candidates": [c for c in plan["candidates"] if c["sha"] == lease_sha]})
    faults["lease_eviction"] = {
        "held": held,
        "after_release": {
            "applied": after["applied"],
            "blob_present": store._blob_path(lease_sha).exists(),
        },
    }
    store.clear_staging(force=True)
    passed = (
        not faults["staged_write"]["blob_published"]
        and faults["staged_write"]["retry_published"]
        and faults["corrupt_generation"]["rolled_back"]
        and not faults["interrupted_cleanup"]["blob_present_during_crash"]
        and faults["lease_eviction"]["held"]["blob_present"]
        and not faults["lease_eviction"]["held"]["applied"]
        and not faults["lease_eviction"]["after_release"]["blob_present"]
        and bool(after["applied"])
    )
    receipt("faults.json", {"passed": passed, "faults": faults})
    if not passed:
        raise SystemExit("Fault qualification failed")
    return faults


def cmd_archive_restore():
    from scripts.loopqwen_v2_retain import ARCHIVE as V2_ARCHIVE
    from scripts.loopqwen_v2_retain import restore as restore_v2

    store = open_store()
    proof = read(V2_ARCHIVE / "correction.json")
    destination = Path(tempfile.mkdtemp(prefix="v21-v2-archive-", dir=ROOT / "outputs"))
    try:
        restore_v2("correction", destination)
        members = {
            name: sha256_file(destination / name) == sha
            for name, sha in proof["members"].items()
        }
        imported = store.read_manifest(
            store.find_manifest("imports/research/results/loopqwen-v2")[0]
        )
        imported_zip = imported["files"].get("correction.zip")
        result = {
            "archive": proof["archive"],
            "archive_bytes": proof["bytes"],
            "restored": destination.name,
            "members": len(members),
            "all_match": all(members.values()),
            "store_import_matches_archive": imported_zip == proof["archive"],
            "member_matches": members,
        }
    finally:
        shutil.rmtree(destination, ignore_errors=True)
    receipt("archive-restore.json", result)
    if not result["all_match"]:
        raise SystemExit("v2 archive restore failed")
    return result


def cmd_backup_local():
    """Exercise restic against an explicit local target and record its non-qualifying status."""
    store = open_store()
    repo = ROOT / "outputs" / "v21-restic-local"
    repo.mkdir(parents=True, exist_ok=True)
    manifest = store.find_manifest("imports/exports/loopqwen-v2")[0]
    body = store.read_manifest(manifest)
    paths = [
        store._blob_path(sha)
        for sha in sorted(set(body["files"].values()))
    ]
    if not shutil.which("restic"):
        result = {
            "status": "blocked_no_restic",
            "qualifying_physical_separation": False,
            "local_copy_retained": True,
            "note": "restic is not installed; no backup is claimed.",
        }
        receipt("backup-local.json", result)
        return result
    backup = store.restic_backup(
        paths, repo, tags=["qualification", "published"], qualifying=False
    )
    verify = store.restic_verify(
        repo,
        backup["snapshot"],
        {path.name: path.name for path in paths},
        ROOT / "outputs" / "v21-restic-restore",
        manifest=manifest,
        qualifying=False,
    )
    result = {
        "status": "verified_nonqualifying",
        "backup": backup,
        "verify": verify,
        "qualifying_physical_separation": False,
        "retention": store.config["restic"]["retention"],
        "note": (
            "Destination is on the same physical volume. Verified bytes are not counted "
            "as an independent copy and unique evidence is never evicted."
        ),
    }
    receipt("backup-local.json", result)
    return result


if __name__ == "__main__":
    commands = {
        "import-core": cmd_import_core,
        "restore-check": cmd_restore_check,
        "faults": cmd_faults,
        "archive-restore": cmd_archive_restore,
        "backup-local": cmd_backup_local,
    }
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(*commands, "all"))
    args = parser.parse_args()
    selected = list(commands) if args.action == "all" else [args.action]
    for name in selected:
        commands[name]()
