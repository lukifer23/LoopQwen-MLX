"""A12 confirmation, ordinary retention, and strict adapter-only restore examples."""

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path
import mlx.core as mx
from mlx.utils import tree_flatten
from loopqwen.io import read, save, digest
from loopqwen.store import Store
from loopqwen.v3 import native, features
from scripts import loopqwen_n1_train as train
from scripts.middle_depth_budget import worker
from scripts.native_pair_probe import fingerprint, schema
from scripts.paired_successor import assess, panel
from scripts.paired_successor_data import OUT, STORE
from scripts.native_handoff_panel import ROOT as OLD

RELEASE = Path("adapters/paired-successor")


def export(arm):
    s = Store(root=STORE)
    gens = s.generations("a12/" + arm)
    if len(gens) != 2 or not all(s.verify(g["manifest"])["ok"] for g in gens):
        raise ValueError("bad optimizer pair")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "gen"
        counterpart = "twin" if arm == "mixed" else "mixed"
        if gens[0]["step"] == s.generations("a12/" + counterpart)[0]["step"]:
            manifest = gens[0]["manifest"]
            s.materialize(manifest, p)
            st = read(p / "state.json")
            source = p / "adapter.safetensors"
        else:
            paired = s.generations("a12/matched-adapters")
            if not paired:
                raise ValueError("No common recoverable horizon")
            manifest = paired[0]["manifest"]
            s.materialize(manifest, p)
            st = read(p / (arm + ".json"))
            source = p / (arm + ".safetensors")
        target = RELEASE / f"{arm}-{st['step']}.safetensors"
        target.parent.mkdir(parents=True, exist_ok=True)
        if digest(source) != st["sha"]["adapter"]:
            raise ValueError("saved artifact")
        if not target.exists():
            shutil.copyfile(source, target)
        assert digest(target) == st["sha"]["adapter"]
        save(
            RELEASE / (arm + ".json"),
            dict(
                step=st["step"],
                arm=arm,
                file=target.name,
                sha=st["sha"]["adapter"],
                tensor_hash=st["fingerprints"]["adapter"],
                init=st["init"],
                optimizer=st["sha"]["optimizer"],
                generations=gens,
                source_manifest=manifest,
                base="98a608c74cfb5ca1beb41c33f76dfd119e5e69eeefabda089eb2c077eac23617",
            ),
        )


def restore(net, arm):
    if arm == "base":
        return "98a608c74cfb5ca1beb41c33f76dfd119e5e69eeefabda089eb2c077eac23617"
    meta = read(RELEASE / (arm + ".json"))
    path = RELEASE / meta["file"]
    if digest(path) != meta["sha"]:
        raise ValueError("adapter hash")
    train.install(net.text)
    tensors = mx.load(str(path))
    if schema(tensors) != schema(dict(tree_flatten(net.text.trainable_parameters()))):
        raise ValueError("adapter schema")
    net.text.load_weights(list(tensors.items()), strict=False)
    net.text.eval()
    if fingerprint(net.text.trainable_parameters()) != meta["tensor_hash"]:
        raise ValueError("restored tensor hash")
    return meta["sha"]


def retention(net, item):
    if item["split"] == "free":
        c = net.new_cache()
        lg = net.feed(item["prompt"], c)
        ids = []
        stop = "length"
        for i in range(item["budget"]):
            t = int(mx.argmax(lg[0]))
            ids.append(t)
            if t in net.eos:
                stop = "eos" if t == net.tok.eos_token_id else "newline"
                break
            if i + 1 < item["budget"]:
                lg = net.feed([t], c)
        raw = net.tok.decode(ids if stop == "length" else ids[:-1])
        norm = lambda s: " ".join(s.casefold().split())
        return dict(
            ids=ids, text=raw, stop=stop, correct=norm(raw) == norm(item["gold"])
        )
    scores = []
    for p, s, nchars in item["requests"]:
        ids = mx.array([p + s[:-1]])
        h = net.text.model(ids, cache=net.new_cache())[:, len(p) - 1 :]
        lg = train.logits_of(net.text, h).astype(mx.float32)
        tok = mx.take_along_axis(lg, mx.array([s])[..., None], axis=-1)[
            ..., 0
        ] - mx.logsumexp(lg, axis=-1)
        scores.append(float(tok.sum()) / (max(nchars, 1) if item["norm"] else 1))
    best = max(range(len(scores)), key=scores.__getitem__)
    return dict(scores=scores, pick=best, correct=best == item["gold"])


def check_release(arm):
    """Verify original saved tensor identities without loading Base or starting Metal."""
    import hashlib
    from safetensors import safe_open

    meta = read(RELEASE / (arm + ".json"))
    file = RELEASE / meta["file"]
    if digest(file) != meta["sha"]:
        raise ValueError("released file digest differs")
    h = hashlib.sha256()
    with safe_open(str(file), framework="numpy") as tensors:
        keys = sorted(tensors.keys())
        count = 0
        for key in keys:
            v = tensors.get_tensor(key)
            if v.dtype.name != "float32":
                raise ValueError(f"Unexpected adapter dtype for {key}")
            h.update(json.dumps([key, list(v.shape), "mlx.core.float32"]).encode())
            h.update(v.tobytes())
            count += v.size
    if h.hexdigest() != meta["tensor_hash"]:
        raise ValueError("released tensor names, shapes or bytes differ")
    return {
        "arm": arm,
        "step": meta["step"],
        "sha": meta["sha"],
        "tensor_hash": h.hexdigest(),
        "keys": len(keys),
        "parameters": count,
    }


def enrolled_horizon(allow_shortfall):
    steps = {read(RELEASE / (arm + ".json"))["step"] for arm in ("mixed", "twin")}
    if len(steps) != 1:
        raise ValueError("Scoring requires equal saved horizons")
    step = steps.pop()
    if step < 5000 and not allow_shortfall:
        raise ValueError(
            f"Both releases are at {step}/5000. Confirmation remains sealed. Use --matched-shortfall only for a declared shorter-horizon assessment."
        )
    return step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "action", choices=("export", "check", "recall", "retention", "example")
    )
    ap.add_argument("arm", choices=("base", "mixed", "twin"))
    ap.add_argument(
        "--matched-shortfall",
        action="store_true",
        help="Score an explicitly declared common shortfall horizon in its own directory",
    )
    a = ap.parse_args()
    if a.action == "check":
        print(json.dumps(check_release(a.arm)))
        return
    output = OUT
    if a.action in ("recall", "retention"):
        step = enrolled_horizon(a.matched_shortfall)
        if step < 5000:
            output = OUT / "shortfall" / str(step)
    if a.action == "export":
        export(a.arm)
        return
    with worker(
        "pair", a.action + "-" + a.arm, root=OUT, budgets={"pair": 21600}
    ) as guard:
        if (
            digest(features.BASE / "model.safetensors")
            != "98a608c74cfb5ca1beb41c33f76dfd119e5e69eeefabda089eb2c077eac23617"
        ):
            raise ValueError("certified Base payload mismatch")
        net = native.Native(features.Frozen())
        sha = restore(net, a.arm)
        if a.action == "retention":
            path = OLD / "retention.jsonl"
            assert digest(path) == read(OLD / "retention-design.json")["panel"]
            items = [json.loads(s) for s in path.read_text().splitlines()]
        else:
            items = (
                panel("confirmation") if a.action == "recall" else panel("drift")[:1]
            )
        dest = output / a.action / a.arm
        for i in range(0, len(items), 8 if a.action == "retention" else 1):
            batch = items[i : i + (8 if a.action == "retention" else 1)]
            f = dest / f"{i:04d}.json"
            if f.is_file() and a.action != "example":
                old = read(f)
                if old["adapter"] != sha or old["ids"] != [v["id"] for v in batch]:
                    raise ValueError("shard identity")
                continue
            start = time.monotonic()
            if a.action == "retention":
                results = []
                for item in batch:
                    guard()
                    t = time.monotonic()
                    r = retention(net, item)
                    results.append(
                        dict(
                            id=item["id"],
                            split=item["split"],
                            task=item["task"],
                            seconds=time.monotonic() - t,
                            **r,
                        )
                    )
            else:
                results = assess(net, batch, guard)
            save(
                f,
                dict(
                    adapter=sha,
                    ids=[v["id"] for v in batch],
                    seconds=time.monotonic() - start,
                    rows=results,
                ),
            )
            guard()


if __name__ == "__main__":
    main()
