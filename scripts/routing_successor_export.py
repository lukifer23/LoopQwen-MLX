"""Release only the fitted routing adapters and verify both local recovery generations."""

import shutil
import tempfile
from pathlib import Path
from loopqwen.store import Store
from loopqwen.io import read, save, digest
from scripts.routing_successor import WORK
from scripts.routing_successor_data import ROOT, OUT


def main():
    release = Path("adapters/routing-successor")
    release.mkdir(exist_ok=True, parents=True)
    store = Store(root=WORK / "store")
    checks = {}
    logs = {}
    for arm in ("k1", "k2"):
        line = "r1/" + arm
        gs = store.generations(line)
        assert len(gs) == 2 and all(store.verify(g["manifest"])["ok"] for g in gs)
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "gen"
            store.materialize(gs[0]["manifest"], p)
            state = read(p / "state.json")
            assert state["step"] == read(ROOT / "pilot.json")["updates"] and state[
                "config"
            ] == digest(ROOT / "pilot.json")
            src = p / "adapter.safetensors"
            target = release / (arm + ".safetensors")
            shutil.copyfile(src, target)
            assert digest(src) == digest(target)
            checks[arm] = dict(
                **state,
                sha=digest(target),
                previous=gs[1]["manifest"],
                manifest=gs[0]["manifest"],
                bytes=target.stat().st_size,
            )
        logs[arm] = [
            r["id"]
            for p in sorted((OUT / "fit").glob(arm + "-*.json"))
            for r in read(p)["records"]
        ]
    assert (
        logs["k1"] == logs["k2"]
        and len(logs["k1"]) == checks["k1"]["step"]
        and checks["k1"]["init"] == checks["k2"]["init"]
    )
    save(release / "release.json", checks)


if __name__ == "__main__":
    main()
