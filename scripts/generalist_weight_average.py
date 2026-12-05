"""Deploy one rank-preserving average of two independently fitted recurrent adapters."""

import argparse
import os
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from loopqwen.io import digest, read, save
from scripts.generalist_fit import RELEASE
from scripts.generalist_material import OUT, ROOT

HORIZONS = {"seed": 3072, "preference": 2048}


def names(stage):
    if stage == "filing-dose":
        return ["anchor-positive-12031-1024", "filing-compact-37003-1024"], "dose-table-37003-half"
    horizon = HORIZONS[stage]
    return [
        f"{stage}-{seed}-{horizon}" for seed in (12031, 28019)
    ], f"average-{stage}-{horizon}"


def reduce_rank(a, b, c, d):
    # AB and CD have rank <= 16. QR reduces the singular-value problem to 32 by 32.
    left, r = np.linalg.qr(np.concatenate((a, c), axis=1))
    right, s = np.linalg.qr(np.concatenate((b.T, d.T), axis=1))
    u, singular, vh = np.linalg.svd((r @ s.T) / 2, full_matrices=False)
    rank = a.shape[1]
    scale = np.sqrt(singular[:rank])
    x = ((left @ u[:, :rank]) * scale).astype(np.float32)
    y = ((scale[:, None] * vh[:rank]) @ right.T).astype(np.float32)
    return x, y, singular


def merge(stage):
    start = time.monotonic()
    parent_names, tag = names(stage)
    paths = [RELEASE / (name + ".safetensors") for name in parent_names]
    destination = RELEASE / (tag + ".safetensors")
    receipt = OUT / "weight-average" / (tag + ".json")
    declared = digest(ROOT / ("filing-dose.md" if stage == "filing-dose" else "weight-average.md"))
    parents = {
        name: digest(path) for name, path in zip(parent_names, paths, strict=True)
    }
    for name, path in zip(parent_names, paths, strict=True):
        if read(path.with_suffix(".json"))["sha256"] != parents[name]:
            raise ValueError(f"Parent changed: {name}")
    if destination.exists() and receipt.exists():
        old = read(receipt)
        meta = read(destination.with_suffix(".json"))
        if (old["parents"], old["design"], old["sha256"]) != (
            parents,
            declared,
            digest(destination),
        ) or old["sha256"] != meta["sha256"]:
            raise ValueError(
                "Existing derived release conflicts with parents or design"
            )
        return old
    if (
        stage == "preference"
        and parent_names[0] + "-q8" != read(OUT / "selection/12031.json")["selected"]
    ):
        raise ValueError("Expected the frozen preference selection")
    tensors = {}
    retained = {}
    lost = full = 0.0
    with ExitStack() as stack:
        first, second = [
            stack.enter_context(safe_open(p, framework="np")) for p in paths
        ]
        first_keys = set(first.keys())
        sites = sorted(
            k.removesuffix(".lora_a") for k in first_keys if k.endswith(".lora_a")
        )
        keys = {"gate"} | {
            site + ext for site in sites for ext in (".lora_a", ".lora_b")
        }
        if not sites or first_keys != keys or set(second.keys()) != keys:
            raise ValueError("Incompatible parameter sites")
        checked = min(
            sites,
            key=lambda key: (
                first.get_slice(key + ".lora_a").get_shape()[0]
                * first.get_slice(key + ".lora_b").get_shape()[1]
            ),
        )
        for site in sites:
            pairs = [
                f.get_tensor(site + ext)
                for f in (first, second)
                for ext in (".lora_a", ".lora_b")
            ]
            a, b, c, d = pairs
            if (
                any(x.dtype != np.float32 for x in pairs)
                or a.shape != c.shape
                or b.shape != d.shape
                or a.shape[1] != 16
                or b.shape[0] != 16
            ):
                raise ValueError((site, [(x.shape, x.dtype) for x in pairs]))
            a, b, c, d = (x.astype(np.float64) for x in pairs)
            x, y, sv = reduce_rank(a, b, c, d)
            tensors[site + ".lora_a"] = np.ascontiguousarray(x)
            tensors[site + ".lora_b"] = np.ascontiguousarray(y)
            # Native LoRA scale 2 multiplies the squared norm by four.
            total = 4 * float(sv @ sv)
            residual = 4 * float(sv[16:] @ sv[16:])
            full += total
            lost += residual
            retained[site] = {"squared_norm": total, "squared_residual": residual}
            if site == checked:
                effective = a @ b + c @ d
                reproduced = 2 * x.astype(np.float64) @ y.astype(np.float64)
                observed = float(np.sum((effective - reproduced) ** 2))
                np.testing.assert_allclose(observed, residual, rtol=1e-6, atol=1e-11)
                dense_check = {"site": site, "squared_residual": observed}
        gates = [float(np.tanh(f.get_tensor("gate").item())) for f in (first, second)]
        tensors["gate"] = np.array(np.arctanh(np.mean(gates)), dtype=np.float32)
    with tempfile.TemporaryDirectory(dir=RELEASE) as tmp:
        tensor = Path(tmp) / destination.name
        save_file(tensors, tensor)
        sha = digest(tensor)
        if destination.exists() and digest(destination) != sha:
            raise ValueError("Refusing to replace different derived weights")
        meta = {
            "sha256": sha,
            "parents": parents,
            "design": declared,
            "kind": "derived rank-16 serving delta",
        }
        os.replace(tensor, destination)
        save(destination.with_suffix(".json"), meta)
    result = {
        **meta,
        "parent_gates": gates,
        "derived_gate": float(np.tanh(tensors["gate"])),
        "sites": retained,
        "dense_reference": dense_check,
        "rank": 16,
        "retained_energy": 1 - lost / full,
        "assembly_seconds": time.monotonic() - start,
        "release_bytes": destination.stat().st_size,
        "implementation": digest(Path(__file__)),
        "raw_factor_dtype": "float32",
    }
    save(receipt, result)
    print(tag, result["retained_energy"], result["assembly_seconds"], sha)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=(*HORIZONS, "filing-dose"))
    merge(p.parse_args().stage)
