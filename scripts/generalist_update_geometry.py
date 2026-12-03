"""Compare the effective learned matrices without confounding their factor bases."""

import argparse
from contextlib import ExitStack

import numpy as np
from safetensors import safe_open

from loopqwen.io import digest, read, save
from scripts.generalist_fit import RELEASE
from scripts.generalist_material import OUT


def moments(a, b, c, d):
    # Frobenius inner products of AB and CD, using only rank-by-rank products.
    def inner(a, b, c, d):
        return float(np.sum((a.T @ c) * (b @ d.T)))

    return np.array([inner(a, b, a, b), inner(c, d, c, d), inner(a, b, c, d)])


def metrics(sums):
    a, b, dot = sums
    return {
        "first_frobenius": float(np.sqrt(a)),
        "second_frobenius": float(np.sqrt(b)),
        "cosine": float(dot / np.sqrt(a * b)) if a and b else None,
        "difference_frobenius": float(np.sqrt(max(0, a + b - 2 * dot))),
    }


def compare(first, second, relative_to=None):
    origins = list(relative_to or ())
    if len(origins) == 1:
        origins *= 2
    if len(origins) not in (0, 2):
        raise ValueError("Supply one shared origin or two separate origins")
    paths = [RELEASE / (name + ".safetensors") for name in [first, second, *origins]]
    hashes = [digest(path) for path in paths]
    for path, sha in zip(paths, hashes, strict=True):
        if read(path.with_suffix(".json"))["sha256"] != sha:
            raise ValueError(path)
    with ExitStack() as stack:
        banks = [stack.enter_context(safe_open(path, framework="np")) for path in paths]
        left, right = banks[:2]
        keys = set(left.keys())
        stems = sorted(k.removesuffix(".lora_a") for k in keys if k.endswith(".lora_a"))
        if any(keys != set(bank.keys()) for bank in banks[1:]) or keys != {
            "gate",
            *(site + suffix for site in stems for suffix in (".lora_a", ".lora_b")),
        }:
            raise ValueError("Different update sites")
        per_layer = {}
        per_site = {}
        total = np.zeros(3)
        checked = min(
            stems,
            key=lambda k: (
                np.prod(left.get_slice(k + ".lora_a").get_shape()[:1])
                * left.get_slice(k + ".lora_b").get_shape()[-1]
            ),
        )
        for site in stems:
            a, b, c, d = [
                bank.get_tensor(site + suffix).astype(np.float64)
                for bank in (left, right)
                for suffix in (".lora_a", ".lora_b")
            ]
            if site == checked:
                x, y = 2 * (a @ b), 2 * (c @ d)
            if origins:
                # Concatenate factors to represent AB - P Q exactly at rank up to 32.
                a0, b0, c0, d0 = [
                    bank.get_tensor(site + suffix).astype(np.float64)
                    for bank in banks[2:]
                    for suffix in (".lora_a", ".lora_b")
                ]
                if site == checked:
                    x -= 2 * (a0 @ b0)
                    y -= 2 * (c0 @ d0)
                a, b = np.concatenate((a, a0), axis=1), np.concatenate((b, -b0), axis=0)
                c, d = np.concatenate((c, c0), axis=1), np.concatenate((d, -d0), axis=0)
            # Generalist constructs each native LoRA with scale=2; fusion adds
            # the transpose of 2*AB to the Linear weight.
            m = 4 * moments(a, b, c, d)
            if site == checked:
                dense = [np.vdot(x, x), np.vdot(y, y), np.vdot(x, y)]
                np.testing.assert_allclose(m, dense, rtol=1e-8, atol=1e-12)
            layer = site.split(".")[3]
            per_layer.setdefault(layer, np.zeros(3))
            per_layer[layer] += m
            total += m
            per_site[site] = metrics(m)
        result = {
            "first": first,
            "second": second,
            "hashes": hashes[:2],
            "scale": 2,
            "gates": [
                float(np.tanh(bank.get_tensor("gate").item())) for bank in (left, right)
            ],
            "joint": metrics(total),
            "by_layer": {k: metrics(v) for k, v in per_layer.items()},
            "sites": per_site,
            "dense_reference_site": checked,
            "scope": "Pre-quantization effective low-rank updates at the same physical sites. Concatenated matrices use Frobenius weighting. The additional attention visit shares its layer and has a separate reported nonlinear gate. Directional similarity does not establish response equivalence.",
        }
        suffix = ""
        if origins:
            result["origins"] = origins
            result["origin_hashes"] = hashes[2:]
            result["gate_changes"] = [
                g - float(np.tanh(b.get_tensor("gate").item()))
                for g, b in zip(result["gates"], banks[2:], strict=True)
            ]
            suffix = "-relative-to-" + "--".join(dict.fromkeys(origins))
    save(OUT / "update-geometry" / (first + "-vs-" + second + suffix + ".json"), result)
    print(first, second, len(per_site), result["joint"], result["gates"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("first")
    cli.add_argument("second")
    cli.add_argument(
        "--relative-to",
        nargs="+",
        help="Subtract one shared starting adapter or each arm’s own starting adapter",
    )
    compare(**vars(cli.parse_args()))
