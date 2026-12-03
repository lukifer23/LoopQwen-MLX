"""Represent the full signed specialist change and test rank truncation as an explanation."""

import argparse
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from loopqwen.io import digest, read, save
from scripts.generalist_fit import RELEASE
from scripts.generalist_material import ROOT
from scripts.generalist_procedure_transfer import FOLDER, INITIAL, PARENT, SPECIALIST

EXACT = "procedure-exact-12031"
RANK_DESIGN = ROOT / "procedure-rank.md"


def merge():
    start = time.monotonic()
    assembled = read(FOLDER / "assembly.json")
    sources = [RELEASE / (PARENT + ".safetensors"), SPECIALIST, INITIAL]
    identity = {str(p): digest(p) for p in sources}
    if identity != assembled["parents"]:
        raise ValueError(
            "Three parent releases differ from the compressed intervention"
        )
    general, trained, initial = (load_file(p) for p in sources)
    expanded = {}
    errors = {}
    rng = np.random.default_rng(7392)
    for site in assembled["sites"]:
        full = "text." + site
        a, b = [general[full + "." + key] for key in ("lora_a", "lora_b")]
        at, bt = [trained[site + "." + key] for key in ("lora_a", "lora_b")]
        ai, bi = [initial[site + "." + key] for key in ("lora_a", "lora_b")]
        if not (a.shape == at.shape == ai.shape and b.shape == bt.shape == bi.shape):
            raise ValueError(f"Incompatible factors at {site}")
        left = np.concatenate([a, at, ai], axis=1)
        right = np.concatenate([b, bt, -bi], axis=0)
        x = rng.standard_normal((8, a.shape[0]))
        original = ((x @ a) @ b + (x @ at) @ bt - (x @ ai) @ bi) * 2
        packed = ((x @ left) @ right) * 2
        errors[site] = float(np.max(np.abs(original - packed)))
        np.testing.assert_allclose(packed, original, rtol=1e-10, atol=1e-10)
        general[full + ".lora_a"] = left
        general[full + ".lora_b"] = right
        expanded[full] = left.shape[1]
    if len(expanded) != 22 or set(expanded.values()) != {48}:
        raise ValueError("Expected all 22 affected sites")
    dest = RELEASE / (EXACT + ".safetensors")
    with tempfile.TemporaryDirectory(dir=RELEASE) as tmp:
        p = Path(tmp) / dest.name
        save_file(general, p)
        sha = digest(p)
        meta = {
            "kind": "exact signed model update before native fusion and quantization",
            "sha256": sha,
            "parents": identity,
            "design": digest(RANK_DESIGN),
            "expanded_ranks": expanded,
        }
        receipt = FOLDER / "exact-assembly.json"
        if dest.exists():
            if digest(dest) != sha:
                raise ValueError("Different exact release exists")
            if dest.with_suffix(".json").exists() and receipt.exists():
                if (
                    read(dest.with_suffix(".json")) != meta
                    or read(receipt)["sha256"] != sha
                ):
                    raise ValueError("Metadata differs")
                print("Verified", sha)
                return
        os.replace(p, dest)
        save(dest.with_suffix(".json"), meta)
    save(
        receipt,
        {
            **meta,
            "raw_bytes": dest.stat().st_size,
            "seconds": time.monotonic() - start,
            "largest_absolute_probe_errors_float64": errors,
        },
    )
    print(EXACT, sha, dest.stat().st_size, max(errors.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("merge",))
    p.parse_args()
    merge()
