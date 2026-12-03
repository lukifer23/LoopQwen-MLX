"""Halve the effective trained update to pinned Base and publish a portable derived delta."""

import tempfile
import time
from pathlib import Path

import mlx.core as mx

from loopqwen.io import digest, read, save
from scripts.generalist_fit import BUDGET, RELEASE
from scripts.generalist_material import OUT, ROOT
from scripts.middle_depth_budget import worker
from scripts.procedure_release import publish_delta


def convert():
    source = RELEASE / "preference-12031-512.safetensors"
    target = RELEASE / "half-preference-12031-512.safetensors"
    parent = read(source.with_suffix(".json"))
    identity = {
        "parent": digest(source),
        "coefficient": 0.5,
        "design": digest(ROOT / "magnitude.md"),
    }
    if identity["parent"] != parent["sha256"]:
        raise ValueError(source)
    if target.is_file():
        existing = read(target.with_suffix(".json"))
        if existing["identity"] != identity or digest(target) != existing["sha256"]:
            raise ValueError("Existing derived release differs")
        return
    with worker("eval", "half-preference-12031-512-convert", root=OUT, budgets=BUDGET):
        begin = time.monotonic()
        values = mx.load(str(source))
        pairs = {s.removesuffix(".lora_b") for s in values if s.endswith(".lora_b")}
        if not pairs or set(values) != {
            "gate",
            *[n + x for n in pairs for x in (".lora_a", ".lora_b")],
        }:
            raise ValueError("Unexpected adapter schema")
        new = dict(values)
        for prefix in pairs:
            name = prefix + ".lora_b"
            new[name] = values[name] * 0.5
        new["gate"] = mx.arctanh(0.5 * mx.tanh(values["gate"]))
        mx.eval(new)
        with tempfile.TemporaryDirectory() as temp:
            delta = Path(temp) / "derived.safetensors"
            mx.save_safetensors(str(delta), new)
            restored = mx.load(str(delta))
            if not all(
                bool(mx.array_equal(expected, restored[k]))
                for k, expected in new.items()
            ):
                raise ValueError("Saved adapter changed")
            state = {
                "identity": identity,
                "matrices": len(pairs),
                "parent_gate": float(mx.tanh(values["gate"])),
                "gate": float(mx.tanh(restored["gate"])),
                "conversion_seconds": time.monotonic() - begin,
                "parent_optimizer_manifest": parent["manifest"],
                "origin": "Deterministic serving derivative of the preference fit. Resume optimization from its parent lineage.",
            }
            released = publish_delta(delta, target, state, None)
        save(OUT / "magnitude/half.json", released)
        print(released)


if __name__ == "__main__":
    convert()
