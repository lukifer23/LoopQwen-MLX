"""Time and price resident hybrid channels, serialized handoffs, exact replay and lookup."""

import argparse
import json
import re
import struct
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import psutil
from mlx_lm.models.cache import ArraysCache, KVCache, QuantizedKVCache

from loopqwen.io import digest, read, save
from loopqwen.v3 import features, native
from scripts.middle_depth_budget import sample, worker
from scripts.native_cost_panel import PANEL
from scripts.native_handoff import SHA, generate, load_weights, timed

OUT = Path("docs/measurements/native-cost")
MODES = ("full", "gdn", "kv", "equal_kv", "quant_hybrid", "empty", "tokens", "keyed")
PIN = "d40f0a25730192f5d8e92369dd05b6c8c1dd428fc55d5818f44a453bc9f7eef5"


class SuffixKV(KVCache):
    """RoPE sees the absolute offset. The contiguous cache stores only surviving keys."""

    def __init__(self, keys, values, original_length):
        super().__init__()
        self.keys, self.values = keys, values
        self.gap = original_length - keys.shape[2]
        self.offset = original_length

    def update_and_fetch(self, keys, values):
        self.offset -= self.gap
        try:
            return super().update_and_fetch(keys, values)
        finally:
            self.offset += self.gap

    def make_mask(self, *args, **kwargs):
        self.offset -= self.gap
        try:
            return super().make_mask(*args, **kwargs)
        finally:
            self.offset += self.gap


def prefill(net, ids, guard):
    c = net.new_cache()
    for i in range(0, len(ids), 128):
        net.text.model(mx.array([ids[i : i + 128]]), cache=c)
        mx.eval(
            [
                a
                for layer in c
                for a in (
                    layer.cache
                    if isinstance(layer, ArraysCache)
                    else [layer.keys, layer.values]
                )
            ]
        )
        guard()
    return c


def persist(net, mode, cache, row, path, keep):
    values = {}
    if mode == "empty":
        path.write_bytes(b"")
    elif mode == "tokens":
        path.write_bytes(struct.pack(f"<{len(row['ids'])}I", *row["ids"]))
    elif mode == "keyed":
        text = net.tok.decode(row["ids"])
        records = dict(re.findall(r"^(Unit [0-9]{2}): ([0-9]{4})$", text, re.MULTILINE))
        path.write_text(json.dumps(records, separators=(",", ":")))
    else:
        for i, c in enumerate(cache):
            if isinstance(c, ArraysCache):
                if mode in ("gdn", "full", "quant_hybrid"):
                    for j, a in enumerate(c.cache):
                        values[f"{i}.g{j}"] = a
            elif mode != "gdn":
                k, v = c.keys_and_values()
                for label, a in (("k", k), ("v", v)):
                    if mode == "equal_kv":
                        a = a[:, :, -keep:, :]
                    if mode == "quant_hybrid":
                        for j, part in enumerate(mx.quantize(a, group_size=64, bits=4)):
                            values[f"{i}.{label}{j}"] = part
                    else:
                        values[f"{i}.{label}"] = a
        mx.eval(values)
        mx.save_safetensors(
            str(path), values, metadata={"mode": mode, "length": str(row["length"])}
        )
    inventory = {k: [list(v.shape), str(v.dtype), v.nbytes] for k, v in values.items()}
    return inventory


def restore(net, mode, path, guard):
    if mode == "empty":
        return net.new_cache()
    if mode == "tokens":
        blob = path.read_bytes()
        return prefill(net, list(struct.unpack(f"<{len(blob) // 4}I", blob)), guard)
    if mode == "keyed":
        return json.loads(path.read_bytes())
    data, metadata = mx.load(str(path), return_metadata=True)
    mx.eval(data)
    c = net.new_cache()
    for i in net.gdn:
        if f"{i}.g0" in data:
            c[i].cache = [data[f"{i}.g{j}"] for j in (0, 1)]
    for i in net.attn:
        if mode == "quant_hybrid":
            q = QuantizedKVCache(group_size=64, bits=4)
            q.keys, q.values = (
                [data[f"{i}.{t}{j}"] for j in range(3)] for t in ("k", "v")
            )
            q.offset = int(metadata["length"])
            c[i] = q
        elif f"{i}.k" in data:
            c[i] = (
                SuffixKV(data[f"{i}.k"], data[f"{i}.v"], int(metadata["length"]))
                if mode == "equal_kv"
                else c[i]
            )
            c[i].keys, c[i].values = data[f"{i}.k"], data[f"{i}.v"]
            c[i].offset = int(metadata["length"])
    return c


def measure(net, row, guard, folder):
    times = defaultdict(float)
    with timed(times, "prefill"):
        cache = prefill(net, row["ids"], guard)
    gdn_bytes = sum(a.nbytes for i in net.gdn for a in cache[i].cache)
    kv_bytes = sum(a.nbytes for i in net.attn for a in cache[i].keys_and_values())
    normal = gdn_bytes + kv_bytes
    keep = min(row["length"], gdn_bytes // (kv_bytes // row["length"]))
    shared_peak = mx.get_peak_memory()
    alloc = sum(c.nbytes for c in cache)
    records = {}
    for mode in MODES:
        # Original prefix is shared compute across alternatives in this measurement.
        # Each stand-alone cost below explicitly charges the prefill it requires.
        path = folder / "history.safetensors"
        profile = defaultdict(float)
        with timed(profile, "save"):
            layout = persist(net, mode, cache, row, path, keep)
        size = path.stat().st_size
        payload = sum(v[2] for v in layout.values()) if layout else size
        costs = []
        for rep in range(3):
            for query in row["queries"]:
                guard()
                mx.synchronize()
                start = time.perf_counter()
                fresh = restore(net, mode, path, guard)
                mx.synchronize()
                ready = time.perf_counter()
                if mode == "keyed":
                    name = re.search(
                        r"code for (Unit [0-9]{2})\?", net.tok.decode(query["suffix"])
                    )[1]
                    answer = fresh.get(name)
                    first = time.perf_counter()
                    pred = {
                        "text": answer,
                        "answer": answer,
                        "token_ids": [],
                        "stop": "lookup",
                    }
                else:
                    lg = net.feed(query["suffix"], fresh)
                    int(mx.argmax(lg[0]))
                    first = time.perf_counter()
                    pred = generate(net, fresh, lg)
                mx.synchronize()
                done = time.perf_counter()
                correct = pred["answer"] == query["gold"]
                costs.append(
                    {
                        "rep": rep,
                        "name": query["name"],
                        "gold": query["gold"],
                        "correct": correct,
                        "prediction": pred,
                        "restore_s": ready - start,
                        "first_token_s": first - start,
                        "answer_s": done - start,
                    }
                )
                del fresh
        records[mode] = {
            "serialized_bytes": size,
            "tensor_or_payload_bytes": payload,
            "delta_hybrid_bytes": payload - normal,
            "save_s": profile["save"],
            "prefill_s": times["prefill"] if mode in MODES[:5] else 0.0,
            "layout": layout,
            "peak_mlx_process": mx.get_peak_memory(),
            "mlx_active": mx.get_active_memory(),
            "mlx_cached": mx.get_cache_memory(),
            "rss": psutil.Process().memory_info().rss,
            "requests": costs,
        }
        path.unlink()
    assert [r["prediction"] for r in records["tokens"]["requests"]] == [
        r["prediction"] for r in records["full"]["requests"]
    ]
    return {
        "id": row["id"],
        "length": row["length"],
        "n": row["n"],
        "retained_positions": keep,
        "normal_payload": normal,
        "normal_rounded_arrays": alloc,
        "prefill_peak": shared_peak,
        "modes": records,
        "system": sample(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["base", "tuned"])
    args = ap.parse_args()
    assert digest(PANEL) == PIN
    with (
        worker("serving", args.arm, root=OUT, budgets={"serving": 1800}) as guard,
        tempfile.TemporaryDirectory() as folder,
    ):
        net = native.Native(features.Frozen())
        if args.arm == "tuned":
            w = load_weights(net.text)
            net.text.load_weights(list(w["tuned"].items()), strict=False)
            del w
        for line in PANEL.read_text().splitlines():
            row = json.loads(line)
            path = OUT / args.arm / (row["id"] + ".json")
            if path.exists():
                old = read(path)
                assert (
                    old["panel"] == PIN
                    and old["arm"] == args.arm
                    and old["id"] == row["id"]
                )
                continue
            guard(force=True)
            record = measure(net, row, guard, Path(folder))
            save(
                path,
                dict(
                    **record,
                    panel=PIN,
                    arm=args.arm,
                    adapter=SHA if args.arm == "tuned" else None,
                ),
            )
            print(args.arm, row["length"], row["n"], row["member"], flush=True)


if __name__ == "__main__":
    main()
