"""Separate transient handoff allocations on one frozen 4096-token serving history."""

import gc
import json
import resource
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import psutil

from loopqwen.io import save
from loopqwen.v3 import features, native
from scripts.middle_depth_budget import worker
from scripts.native_cost import MODES, OUT, PANEL, persist, prefill, restore
from scripts.native_handoff import load_weights


def usage():
    mx.synchronize()
    return {
        "active": mx.get_active_memory(),
        "peak": mx.get_peak_memory(),
        "cached": mx.get_cache_memory(),
        "rss": psutil.Process().memory_info().rss,
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def main():
    row = next(
        x
        for s in PANEL.read_text().splitlines()
        if (x := json.loads(s))["length"] == 4096 and x["n"] == 12
    )
    with (
        worker("serving", "allocation", root=OUT, budgets={"serving": 1800}) as guard,
        TemporaryDirectory() as temp,
    ):
        net = native.Native(features.Frozen())
        weights = load_weights(net.text)
        net.text.load_weights(list(weights["tuned"].items()), strict=False)
        del weights
        report = {}
        for mode in MODES:
            gc.collect()
            mx.clear_cache()
            mx.reset_peak_memory()
            before = usage()
            c = prefill(net, row["ids"], guard) if mode in MODES[:5] else None
            after = usage()
            keep = 0
            if c is not None:
                size = sum(v.nbytes for i in net.gdn for v in c[i].cache)
                per_token = (
                    sum(v.nbytes for i in net.attn for v in c[i].keys_and_values())
                    // row["length"]
                )
                keep = min(row["length"], size // per_token)
            path = Path(temp) / "history.safetensors"
            persist(net, mode, c, row, path, keep)
            saved = usage()
            guard(force=True)
            del c
            mx.clear_cache()
            cleared = usage()
            mx.reset_peak_memory()
            recovered = restore(net, mode, path, guard)
            loaded = usage()
            del recovered
            report[mode] = {
                "before": before,
                "after_prefill": after,
                "after_save": saved,
                "after_releasing_prefix": cleared,
                "after_restore": loaded,
                "serialized_bytes": path.stat().st_size,
            }
            path.unlink()
            guard(force=True)
        save(
            OUT / "allocation.json",
            {"item": row["id"], "modes": report, "adapter_tensor_bytes": 9338880 * 4},
        )


if __name__ == "__main__":
    main()
