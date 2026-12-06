"""Audit scaled checkpoint rotation against the store journal, index and live files."""

import argparse
import json
import sqlite3
from collections import defaultdict
from contextlib import closing

from loopqwen.io import digest, read, save
from scripts.generalist_fit import STORE
from scripts.generalist_service_scale_fit import ARMS, FOLDER, OUT


def audit(arm, events, db, folder=FOLDER):
    tag = arm.removesuffix("-q8")
    proof = OUT / "verified-resume" / (tag + ".json")
    fit = read(folder / (arm + "-fit.json"))
    verified = read(proof)
    lineage = verified["lineage"]
    reason = "retained rotation in " + lineage
    published = {}
    retired = set()
    removals = defaultdict(list)
    totals = {}
    for event in events:
        detail = event["detail"]
        kind = event["kind"]
        if detail.get("lineage") == lineage:
            if kind == "generation":
                published[detail["manifest"]] = detail["step"]
            if kind == "generation_retired":
                retired.add(detail["manifest"])
        if detail.get("reason") == reason:
            key = detail["manifest"]
            if kind == "generation_release":
                removals[key].append(detail["sha"])
            if kind == "generation_released":
                totals[key] = detail["bytes"]
                if detail["blobs"] != len(removals[key]):
                    raise ValueError(("Unaccounted released blobs", arm, key))
    kept = {r["manifest"] for r in verified["generations"]}
    if (
        sorted(published.values()) != list(range(64, 6145, 64))
        or retired != set(published) - kept
        or retired != set(totals)
        or set(removals) != retired
        or len(kept) != 2
    ):
        raise ValueError(("Incomplete generation rotation", arm))
    for key, hashes in removals.items():
        pack = folder / "fit" / f"{lineage.split('/')[-1]}-{published[key]}.json"
        if read(pack)["manifest"] != key:
            raise ValueError(("Training receipt changed", pack))
        for sha in hashes:
            if (STORE / "blobs" / sha[:2] / sha).exists() or db.execute(
                "SELECT 1 FROM blobs WHERE sha=?", (sha,)
            ).fetchone():
                raise ValueError(("Released content still present", arm, sha))
    return {
        "fresh_restore_receipt": digest(proof),
        "release": fit["weights"],
        "published": len(published),
        "removed_generations": len(retired),
        "removed_blob_entries": sum(map(len, removals.values())),
        "removed_blob_logical_bytes": sum(totals.values()),
        "retained_steps": sorted(published[k] for k in kept),
        "retained_apfs_private_bytes": fit["storage"]["apfs_private"],
        "retired": [
            {"step": published[k], "manifest": k, "released_bytes": totals[k]}
            for k in sorted(retired, key=published.get)
        ],
    }


def report(modulation=False):
    arms, folder, prefix = ARMS, FOLDER, "generalist/scale-"
    if modulation:
        from scripts.generalist_modulation_fit import ARMS as MODULATED
        from scripts.generalist_modulation_fit import DEST

        arms, folder, prefix = MODULATED, DEST, "generalist/modulation-"
    with (STORE / "journal/events.jsonl").open() as f:
        events = [json.loads(line) for line in f if prefix in line]
    with closing(sqlite3.connect(f"file:{STORE}/index.sqlite?mode=ro", uri=True)) as db:
        rows = {
            arm: audit(arm, events, db, folder)
            for arm in arms
            if (folder / (arm + "-fit.json")).is_file()
        }
    if not rows:
        raise ValueError("No completed native fits")
    save(
        folder / "checkpoint-rotation.json",
        {
            "arms": rows,
            "scope": "The journal supplies cumulative logical bytes rotated out. The index and live blob paths were checked for each removed tensor and sidecar. The retained total measures APFS private bytes for the published release, sidecar and latest two optimizer generations. Volume-wide free space includes other applications.",
        },
    )
    for arm, r in rows.items():
        print(
            arm,
            r["removed_generations"],
            r["removed_blob_logical_bytes"],
            r["retained_apfs_private_bytes"],
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--modulation", action="store_true")
    report(**vars(cli.parse_args()))
