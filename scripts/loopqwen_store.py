"""Operate the LoopQwen v2.1 content-addressed store.

Every command except ``inventory`` mutates only the configured store root (or an
explicit restore destination). ``cleanup plan`` never mutates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from loopqwen.io import save
from loopqwen.store import (
    CONFIG_PATH,
    Store,
    atomic_json,
    inventory_tree,
    load_config,
)


def open_store(args):
    config = load_config(args.config)
    store = Store(args.root or config["root"], config)
    return store, config


def cmd_info(args):
    store, config = open_store(args)
    print(
        json.dumps(
            {
                "root": str(store.root),
                "config": config,
                "space": store.space(),
                "working_bytes": store.working_bytes(),
                "refs": [
                    dict(row)
                    for row in store.db.execute(
                        "SELECT name, manifest, updated FROM refs ORDER BY name"
                    )
                ],
            },
            indent=1,
        )
    )


def cmd_inventory(args):
    store, _ = open_store(args)
    roots = [Path(p) for p in (args.path or ["."])]
    receipt = {
        "store": store.inventory(include_private=not args.fast),
        "trees": [inventory_tree(p, include_private=not args.fast) for p in roots],
    }
    if args.output:
        save(args.output, receipt)
    print(json.dumps(receipt, indent=1)[:4000])


def cmd_import(args):
    store, _ = open_store(args)
    receipt = store.import_tree(
        args.path,
        args.name,
        kind=args.kind,
        recipe=args.recipe,
        protected=not args.disposable,
    )
    print(json.dumps({**receipt, "manifest": receipt["manifest"]}, indent=1))


def cmd_verify(args):
    store, _ = open_store(args)
    if args.all:
        receipt = store.verify_all_refs(contents=not args.metadata_only)
    else:
        receipt = store.verify(args.manifest, contents=not args.metadata_only)
    if args.output:
        save(args.output, receipt)
    # The receipt is the evidence. A truncated copy on stdout is not parseable and
    # cannot be compared with a later state, so print the failures by name instead.
    bad = [
        name
        for name, body in receipt.items()
        if isinstance(body, dict) and body.get("ok") is False
    ]
    print(
        json.dumps(
            {
                "refs": len(receipt),
                "failed_refs": bad,
                "ok": not bad,
                "output": str(args.output) if args.output else None,
            },
            indent=1,
        )
    )
    if not receipt.get("ok", all(v["ok"] for v in receipt.values())):
        raise SystemExit(1)


def cmd_materialize(args):
    store, _ = open_store(args)
    manifest = args.manifest
    if not manifest.startswith(("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "a", "b", "c", "d", "e", "f")):
        ref = store.get_ref("refs/" + manifest if not manifest.startswith("refs/") else manifest)
        if ref is None:
            ref = store.get_ref(manifest)
        if ref is not None:
            manifest = ref["manifest"]
    receipt = store.materialize(manifest, args.destination, verify=not args.fast, replace=args.replace)
    if args.receipt:
        save(args.receipt, receipt)
    print(json.dumps(receipt, indent=1))


def cmd_recover(args):
    store, _ = open_store(args)
    cleanup = store.recover_cleanup()
    staging = store.clear_staging(force=args.force)
    index = store.rebuild_index()
    receipt = {"cleanup": cleanup, "staging": staging, "index": index}
    if args.output:
        save(args.output, receipt)
    print(json.dumps(receipt, indent=1))


def cmd_cleanup(args):
    store, _ = open_store(args)
    if args.action == "plan":
        plan = store.cleanup_plan()
        if args.output:
            save(args.output, plan)
        print(json.dumps(plan, indent=1)[:6000])
    else:
        if not args.plan:
            raise SystemExit("cleanup apply requires --plan")
        plan = json.loads(Path(args.plan).read_text())
        receipt = store.cleanup_apply(plan)
        if args.output:
            save(args.output, receipt)
        print(json.dumps(receipt, indent=1))


def cmd_backup(args):
    store, _ = open_store(args)
    receipt = store.restic_backup(
        [Path(p) for p in args.path],
        args.repo,
        tags=args.tag,
        qualifying=args.qualifying,
    )
    if args.output:
        save(args.output, receipt)
    print(json.dumps(receipt, indent=1))


def cmd_verify_backup(args):
    store, _ = open_store(args)
    body = store.read_manifest(args.manifest)
    receipt = store.restic_verify(
        args.repo,
        args.snapshot,
        body["files"],
        args.destination,
        manifest=args.manifest,
        qualifying=args.qualifying,
    )
    if args.output:
        save(args.output, receipt)
    print(json.dumps(receipt, indent=1))


def cmd_prune(args):
    store, _ = open_store(args)
    print(store.restic_forget(args.repo))


def cmd_retention(args):
    store, _ = open_store(args)
    if args.action == "plan":
        plan = store.retention_plan()
        if args.output:
            save(args.output, plan)
        # A dry-run plan is a complete, parseable receipt. Truncating it made the
        # stdout copy invalid JSON, which is not usable as an apply-time identifier.
        print(json.dumps(plan, indent=1))
    elif args.action == "reclassify":
        if not args.plan:
            raise SystemExit("retention reclassify requires --plan")
        plan = json.loads(Path(args.plan).read_text())
        receipt = store.retention_reclassify(plan)
        if args.output:
            save(args.output, receipt)
        print(json.dumps({k: v for k, v in receipt.items() if k != "proof"}, indent=1))
    else:
        if not args.plan:
            raise SystemExit("retention apply requires --plan")
        plan = json.loads(Path(args.plan).read_text())
        receipt = store.retention_apply(plan)
        if args.output:
            save(args.output, receipt)
        print(json.dumps(receipt, indent=1))


def cmd_generations(args):
    store, _ = open_store(args)
    print(json.dumps(store.generations(args.lineage), indent=1))


def cmd_lease_check(args):
    """Hold a real lease for a bounded time so eviction can be tested."""
    import time

    store, _ = open_store(args)
    with store.lease(manifests=[args.manifest], note="qualification", ttl=args.seconds + 30):
        print(json.dumps({"manifest": args.manifest, "leased": True}), flush=True)
        time.sleep(args.seconds)


def cmd_configure(args):
    if args.config.exists():
        raise SystemExit(f"Refusing to replace {args.config}")
    config = load_config(args.config)
    if args.root:
        config["root"] = args.root
    atomic_json(args.config, config)
    print(json.dumps(config, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--root")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("configure")
    p.set_defaults(func=cmd_configure)

    p = sub.add_parser("info")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("inventory")
    p.add_argument("--path", nargs="*")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--output", type=Path)
    p.set_defaults(func=cmd_inventory)

    p = sub.add_parser("import")
    p.add_argument("path", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--kind", default="import")
    p.add_argument("--recipe")
    p.add_argument("--disposable", action="store_true")
    p.set_defaults(func=cmd_import)

    p = sub.add_parser("verify")
    p.add_argument("manifest", nargs="?")
    p.add_argument("--all", action="store_true")
    p.add_argument("--metadata-only", action="store_true")
    p.add_argument("--output", type=Path)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("materialize")
    p.add_argument("manifest")
    p.add_argument("destination", type=Path)
    p.add_argument("--replace", action="store_true")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--receipt", type=Path)
    p.set_defaults(func=cmd_materialize)

    p = sub.add_parser("recover")
    p.add_argument("--output", type=Path)
    p.add_argument("--force", action="store_true", help="Discard all staging files")
    p.set_defaults(func=cmd_recover)

    p = sub.add_parser("cleanup")
    p.add_argument("action", choices=("plan", "apply"))
    p.add_argument("--plan")
    p.add_argument("--output", type=Path)
    p.set_defaults(func=cmd_cleanup)

    p = sub.add_parser("retention")
    p.add_argument("action", choices=("plan", "reclassify", "apply"))
    p.add_argument("--plan", type=Path)
    p.add_argument("--output", type=Path)
    p.set_defaults(func=cmd_retention)

    p = sub.add_parser("backup")
    p.add_argument("--repo", required=True)
    p.add_argument("--path", action="append", required=True)
    p.add_argument("--tag", action="append", default=[])
    p.add_argument("--qualifying", action="store_true")
    p.add_argument("--output", type=Path)
    p.set_defaults(func=cmd_backup)

    p = sub.add_parser("verify-backup")
    p.add_argument("--repo", required=True)
    p.add_argument("--snapshot", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--destination", type=Path, required=True)
    p.add_argument("--qualifying", action="store_true")
    p.add_argument("--output", type=Path)
    p.set_defaults(func=cmd_verify_backup)

    p = sub.add_parser("prune")
    p.add_argument("--repo", required=True)
    p.set_defaults(func=cmd_prune)

    p = sub.add_parser("generations")
    p.add_argument("--lineage", required=True)
    p.set_defaults(func=cmd_generations)

    p = sub.add_parser("lease-check")
    p.add_argument("--manifest", required=True)
    p.add_argument("--seconds", type=int, default=30)
    p.set_defaults(func=cmd_lease_check)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
