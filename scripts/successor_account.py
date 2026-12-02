"""Verify retained optimizer generations, local allocation, and actual native worker charges."""

from collections import defaultdict
from pathlib import Path
from loopqwen.io import read, save
from loopqwen.store import Store, apfs_private_bytes
from scripts.paired_successor_data import OUT, STORE
from scripts.routing_successor_data import OUT as ROUTE
from scripts.routing_successor import WORK


def main():
    by = defaultdict(list)
    for root in [OUT, ROUTE]:
        for p in (root / "charges").glob("*.json"):
            r = read(p)
            assert r["status"] != "running", p
            by[r["stage"]].append(r)
    result = {}
    for stage, rows in by.items():
        snaps = [
            s
            for r in rows
            for s in (r["initial"], r.get("last", r["initial"]), r["final"])
        ]
        result[stage] = dict(
            workers=len(rows),
            seconds=sum(r["seconds"] for r in rows),
            peak_mlx=max(s["peak"] for s in snaps),
            pressure_levels=sorted({s["pressure"] for s in snaps}),
            min_available=min(s["available"] for s in snaps),
            min_free=min(s["free"] for s in snaps),
            max_new_swap=max(
                max(r.get("last", r["initial"])["swap"], r["final"]["swap"])
                - r["initial"]["swap"]
                for r in rows
            ),
            failures=[r["reason"] for r in rows if r["status"] != "finished"],
        )
    stores = {}
    for root, lines in (
        (STORE, ["a12/mixed", "a12/twin"]),
        (WORK / "store", ["r1/k1", "r1/k2"]),
    ):
        st = Store(root=root)
        fs = [p for p in root.rglob("*") if p.is_file()]
        private = [apfs_private_bytes(p) for p in fs]
        pairs = {}
        for line in lines:
            gs = st.generations(line)
            assert len(gs) == 2 and all(st.verify(g["manifest"])["ok"] for g in gs)
            pairs[line] = [{k: g[k] for k in ("step", "manifest")} for g in gs]
        stores[str(root)] = dict(
            verified_pairs=pairs,
            logical=sum(p.stat().st_size for p in fs),
            apfs_private_bytes=sum(x for x in private if x is not None),
        )
    save(OUT / "account.json", dict(charges=result, stores=stores))


if __name__ == "__main__":
    main()
