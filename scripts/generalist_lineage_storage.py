"""Price the portable reader and its two validated optimizer generations on the live volume."""

import argparse

from loopqwen.io import digest, read, save
from loopqwen.store import Store, allocated_bytes, apfs_private_bytes
from scripts.generalist_fit import RELEASE, STORE
from scripts.generalist_material import OUT


def measure(tag):
    p = RELEASE / (tag + ".safetensors")
    side = p.with_suffix(".json")
    verified = OUT / "verified-resume" / (tag + ".json")
    proof = read(verified)
    if digest(p) != proof["release"] or read(side)["sha256"] != proof["release"]:
        raise ValueError("Published reader differs from restoration evidence")
    paths = {p: "released tensor", side: "release metadata"}
    db = Store(root=STORE)
    try:
        gens = db.generations(proof["lineage"])
        if len(gens) != 2 or [r["manifest"] for r in gens] != [
            r["manifest"] for r in proof["generations"]
        ]:
            raise ValueError("The retained optimizer horizons have advanced")
        for entry, rec in zip(gens, proof["generations"], strict=True):
            sha = entry["manifest"]
            manifest = db.read_manifest(sha)
            if manifest["files"] != rec["files"]:
                raise ValueError("Restored file identities changed")
            index = db._manifest_path(entry["name"], sha)
            paths[index] = "generation manifest"
            for name, content in manifest["files"].items():
                path = db._blob_path(content)
                if digest(path) != content:
                    raise ValueError(f"Generation blob differs: {name}")
                paths[path] = name
    finally:
        db.close()
    rows = [
        {
            "path": str(path),
            "role": kind,
            "logical": path.stat().st_size,
            "allocated_blocks": allocated_bytes(path),
            "apfs_private": apfs_private_bytes(path),
        }
        for path, kind in paths.items()
    ]
    totals = {
        k: sum(r[k] for r in rows) if all(r[k] is not None for r in rows) else None
        for k in ("logical", "allocated_blocks", "apfs_private")
    }
    save(
        OUT / "storage" / (tag + ".json"),
        {
            "tag": tag,
            "steps": [g["step"] for g in gens],
            "verified_resume": digest(verified),
            "files": rows,
            "totals": totals,
            "scope": "Live release, sidecar, two generation manifests and their unique referenced tensor/metadata blob paths. File block accounting may include shared extents. APFS private bytes exclude shared extents. The shared Base, parents, SQLite store index, refs, Git objects and predictions are outside this incremental file inventory.",
        },
    )
    print(tag, totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    measure(p.parse_args().tag)
