"""Release only the fitted routing adapters and verify both local recovery generations."""

import shutil
import tempfile
from pathlib import Path
from loopqwen.store import Store
from loopqwen.io import read, save, digest
from scripts.routing_successor import WORK
from scripts.routing_successor_data import ROOT, OUT


def export():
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


def example(arm):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from loopqwen.v3 import features
    from scripts.loopqwen_n1 import exemplars
    from scripts.middle_depth_budget import worker
    from scripts.native_pair_probe import schema, fingerprint
    from scripts.routing_successor import BUDGET, install, manifest, decode
    from scripts.routing_successor_data import score

    release = Path("adapters/routing-successor")
    meta = read(release / "release.json")[arm]
    file = release / (arm + ".safetensors")
    assert digest(file) == meta["sha"]
    with worker("routing", "release-" + arm, root=OUT, budgets=BUDGET) as guard:
        frozen = features.Frozen()
        text = frozen.text
        install(text)
        tensors = mx.load(str(file))
        assert schema(tensors) == schema(
            dict(tree_flatten(text.trainable_parameters()))
        )
        text.load_weights(list(tensors.items()), strict=False)
        text.eval()
        assert fingerprint(text.trainable_parameters()) == meta["adapter"]
        item = next(
            r
            for r in manifest("development")
            if r["depth"] == read(ROOT / "pilot.json")["stage"]
        )
        result = decode(
            text,
            frozen.tokenizer,
            exemplars("answer") + item["prompt"],
            int(arm[1]),
            "answer",
            guard,
        )
        save(
            OUT / "release-example" / (arm + ".json"),
            dict(
                item=item["id"],
                adapter=meta["sha"],
                gold=item["gold"],
                prediction=result,
                score=score(result["text"], item["instance"]["nodes"], item["trace"]),
            ),
        )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", choices=["k1", "k2"])
    a = ap.parse_args()
    if a.verify:
        example(a.verify)
    else:
        export()
