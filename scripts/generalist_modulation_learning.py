"""Measure the released matrix changes and compare losses on identical training requests."""

from collections import defaultdict

import numpy as np
from safetensors.numpy import load_file

from loopqwen.io import digest, read, save
from scripts.generalist_fit import RELEASE
from scripts.generalist_modulation_fit import ARMS, DEST, PIN, SEEDS, SOURCE


def released(arm):
    tag = arm.removesuffix("-q8")
    path = RELEASE / (tag + ".safetensors")
    meta = read(path.with_suffix(".json"))
    receipt = read(DEST / (arm + "-fit.json"))
    if digest(path) != receipt["weights"] or meta["parent_sha256"] != digest(SOURCE):
        raise ValueError("Different reader or parent release")
    matrices = load_file(path)
    if len(matrices) != 66 or any(
        not k.endswith(".mix")
        or v.shape != (16, 16)
        or v.dtype != np.float32
        or not np.isfinite(v).all()
        for k, v in matrices.items()
    ):
        raise ValueError("Unexpected released matrix schema")
    stacked = np.stack(list(matrices.values())).astype(float)
    mask = np.eye(16, dtype=bool)
    steps = [
        r
        for end in range(64, 6145, 64)
        for r in read(DEST / "fit" / (tag.removesuffix("-6144") + f"-{end}.json"))[
            "records"
        ]
    ]
    if [r["step"] for r in steps] != list(range(1, 6145)):
        raise ValueError("Incomplete training trajectory")
    norms = np.array([r["gradient_norm"] for r in steps])
    losses = np.array([r["loss"] for r in steps])
    if not (np.isfinite(norms).all() and np.isfinite(losses).all()):
        raise ValueError("Nonfinite native training diagnostics")
    return steps, {
        "release": digest(path),
        "parent": meta["parent_sha256"],
        "serialized_bytes": path.stat().st_size,
        "scalar_count": stacked.size,
        "moved_from_zero": int(np.count_nonzero(stacked)),
        "changed_projections": int(np.any(stacked != 0, axis=(1, 2)).sum()),
        "diagonal_rms": float(np.sqrt(np.mean(stacked[:, mask] ** 2))),
        "off_diagonal_rms": float(np.sqrt(np.mean(stacked[:, ~mask] ** 2))),
        "maximum_absolute": float(np.abs(stacked).max()),
        "mean_online_loss": float(losses.mean()),
        "preclip_norm_median_p95": np.quantile(norms, [0.5, 0.95]).tolist(),
        "gradients_clipped": int((norms > 1).sum()),
        "zero_gradients": int((norms == 0).sum()),
    }


def report():
    records, models = {}, {}
    for arm in ARMS:
        if (DEST / (arm + "-fit.json")).is_file():
            records[arm], models[arm] = released(arm)
    if not models:
        raise ValueError("No verified released matrices")
    contrasts = {}
    for seed in SEEDS:
        names = [a for a in ARMS if f"-{seed}-" in a]
        if not all(a in records for a in names):
            continue
        static, conditional = [records[a] for a in names]
        families = defaultdict(list)
        deltas = []
        for a, b in zip(static, conditional, strict=True):
            for key in ("step", "source", "family", "targets", "shifted"):
                if a[key] != b[key]:
                    raise ValueError(("Different training exposures", key))
            loss = b["loss"] - a["loss"]
            deltas.append(loss)
            families[a["family"]].append(loss)
        contrasts[str(seed)] = {
            "initial_same_example_loss_difference": deltas[0],
            "conditional_minus_static_mean_loss": float(np.mean(deltas)),
            "mean_difference_per_512_updates": np.mean(
                np.reshape(deltas, (-1, 512)), axis=1
            ).tolist(),
            "by_family": {
                f: {"examples": len(v), "mean_difference": float(np.mean(v))}
                for f, v in families.items()
            },
        }
    save(
        DEST / "learned-matrices.json",
        {
            "registration": digest(PIN),
            "releases": models,
            "matched_online_losses": contrasts,
            "scope": "Matrices start at exactly zero. Norms describe saved coefficients. Gate activations depend on the hidden rows in the conditional reader. Each loss is measured on the next training example before its optimizer update; only free generation is a release outcome.",
        },
    )
    print(models, contrasts.keys())


if __name__ == "__main__":
    report()
