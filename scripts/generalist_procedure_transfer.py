"""Move the measured rule-specialist change into one fixed generalist adapter."""

import argparse
import os
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from loopqwen.data.rulebook import answer, world
from loopqwen.io import digest, read, save
from scripts.generalist_fit import RELEASE
from scripts.generalist_material import OUT, ROOT
from scripts.procedure_layout import ROOT as RULES

FOLDER = OUT / "procedure-transfer"
DESIGN = ROOT / "procedure-transfer.md"
COHORT = ROOT / "procedure-transfer-worlds.json"
PARENT = "preference-12031-2048"
TRANSFER = "procedure-transfer-12031"
SPECIALIST = Path("adapters/procedure-p1/rules-k1.safetensors")
INITIAL = Path("adapters/routing-successor/k1.safetensors")


def cohort():
    seen = set()
    originals = {}
    for path in sorted(RULES.glob("rules-*.json")):
        rows = read(path)
        if isinstance(rows, list) and rows and "documents" in rows[0]:
            seen.update(doc for r in rows for doc in r["documents"])
            originals[str(path)] = digest(path)
    if str(RULES / "rules-training.json") not in originals:
        raise ValueError("Missing original training worlds")
    cases = []
    for j in range(192):
        i = j
        while True:
            w = world("generalist-transfer-68413", i, 1 + j % 3)
            if seen.isdisjoint(w["documents"]):
                break
            i += 192
        seen.update(w["documents"])
        answers = [
            [answer(d, q)["value"] for q in w["questions"]] for d in w["documents"]
        ]
        if (
            answers != w["answers"]
            or sum(a != b for a, b in zip(*answers, strict=True)) != 1
        ):
            raise ValueError("World failed the executable edit check")
        cases.append(w)
    save(COHORT, {"design": digest(DESIGN), "excluded": originals, "worlds": cases})
    print(len(cases), digest(COHORT))


def merge():
    parent = RELEASE / (PARENT + ".safetensors")
    destination = RELEASE / (TRANSFER + ".safetensors")
    source = read(SPECIALIST.with_suffix(".json"))
    inputs = {str(p): digest(p) for p in (parent, SPECIALIST, INITIAL)}
    routing = read(INITIAL.with_name("release.json"))["k1"]
    if (
        source["identity"]["start"] != routing["adapter"]
        or inputs[str(INITIAL)] != routing["sha"]
        or source["sha256"] != inputs[str(SPECIALIST)]
        or read(parent.with_suffix(".json"))["sha256"] != inputs[str(parent)]
    ):
        raise ValueError("Parent identity mismatch")
    start = time.monotonic()
    sites = {}
    with ExitStack() as stack:
        g, trained, initial = [
            stack.enter_context(safe_open(str(p), framework="np"))
            for p in (parent, SPECIALIST, INITIAL)
        ]
        general_keys, specialist_keys = g.keys(), trained.keys()
        values = {k: g.get_tensor(k) for k in general_keys}
        if specialist_keys != initial.keys():
            raise ValueError("Specialist sites differ")
        for key in specialist_keys:
            if not key.endswith(".lora_a"):
                continue
            site = key.removesuffix(".lora_a")
            factors = []
            for file, prefix in ((g, "text."), (trained, ""), (initial, "")):
                factors.append(
                    tuple(
                        file.get_tensor(prefix + site + ext).astype(np.float64)
                        for ext in (".lora_a", ".lora_b")
                    )
                )
            (ag, bg), (at, bt), (ai, bi) = factors
            if not (
                ag.shape == at.shape == ai.shape
                and bg.shape == bt.shape == bi.shape
                and ag.shape[1] == bg.shape[0] == 16
            ):
                raise ValueError(site)
            left, r = np.linalg.qr(np.concatenate((ag, at, ai), axis=1))
            right, s = np.linalg.qr(np.concatenate((bg.T, bt.T, -bi.T), axis=1))
            # In these orthonormal coordinates, each product is a 48 by 48 matrix.
            desired = r @ s.T
            general = r[:, :16] @ s[:, :16].T
            u, sv, vh = np.linalg.svd(desired, full_matrices=False)
            scale = np.sqrt(sv[:16])
            a = ((left @ u[:, :16]) * scale).astype(np.float32)
            b = ((scale[:, None] * vh[:16]) @ right.T).astype(np.float32)
            values["text." + key] = np.ascontiguousarray(a)
            values["text." + site + ".lora_b"] = np.ascontiguousarray(b)
            remaining = 4 * float(sv[16:] @ sv[16:])
            sites[site] = {
                "combined_squared_norm": 4 * float(sv @ sv),
                "specialist_change_squared_norm": 4
                * float(np.sum((desired - general) ** 2)),
                "squared_approximation_error": remaining,
            }
            if site.endswith("15.self_attn.k_proj"):
                dense = ag @ bg + at @ bt - ai @ bi
                measured = 4 * float(
                    np.sum((dense - a.astype(np.float64) @ b.astype(np.float64)) ** 2)
                )
                np.testing.assert_allclose(measured, remaining, rtol=1e-5, atol=1e-10)
                sites[site]["dense_check_squared_error"] = measured
    if len(sites) != 22 or not any(
        "dense_check_squared_error" in r for r in sites.values()
    ):
        raise ValueError("Expected 22 shared sites and a dense check")
    with tempfile.TemporaryDirectory(dir=RELEASE) as tmp:
        file = Path(tmp) / destination.name
        save_file(values, file)
        sha = digest(file)
        if destination.exists() and digest(destination) != sha:
            raise ValueError("Conflicting derived release")
        meta = {
            "sha256": sha,
            "parents": inputs,
            "design": digest(DESIGN),
            "kind": "derived rank-16 task arithmetic",
        }
        manifest = destination.with_suffix(".json")
        receipt = FOLDER / "assembly.json"
        if destination.exists() and manifest.exists() and receipt.exists():
            previous = read(receipt)
            if (
                read(manifest) != meta
                or previous["sites"] != sites
                or previous["sha256"] != sha
            ):
                raise ValueError("Prior transfer evidence differs")
            print("Verified existing derived release", sha)
            return
        os.replace(file, destination)
        save(manifest, meta)
    save(
        FOLDER / "assembly.json",
        {
            **meta,
            "sites": sites,
            "seconds": time.monotonic() - start,
            "bytes": destination.stat().st_size,
        },
    )
    print(sha, len(sites))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("cohort", "merge"))
    {"merge": merge, "cohort": cohort}[p.parse_args().stage]()
