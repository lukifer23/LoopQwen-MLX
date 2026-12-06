"""Fit and restore the two enrolled answer-ranking projections in native MLX."""

import argparse
import math
import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from loopqwen.io import digest, read, save
from loopqwen.store import Store
from scripts.generalist_fit import RELEASE, STORE
from scripts.generalist_verifier_features import (
    CACHE,
    READERS,
    allocation,
    authorized,
    examples,
)
from scripts.generalist_verifier_pairs import DEST, PIN
from scripts.middle_depth_budget import worker


def load_features(arm, split):
    root = CACHE / arm / split
    summary = read(DEST / "features" / arm / (split + ".json"))
    rows = {r["id"]: r for r in examples(arm, split)}
    keys, arrays = [], []
    for i, expected in enumerate(summary["blocks"]):
        file = root / f"{32 * i:04d}.safetensors"
        receipt = read(file.with_suffix(".json"))
        if (digest(file), receipt["sha256"], receipt["identity"]["model"]) != (
            expected,
            expected,
            summary["model"],
        ):
            raise ValueError(file)
        keys.extend(receipt["identity"]["ids"])
        arrays.append(mx.load(str(file)))
    if set(keys) != set(rows) or len(keys) != len(rows):
        raise ValueError("Unequal feature and request identities")
    return [rows[k] for k in keys], {
        k: mx.concatenate([batch[k] for batch in arrays]).astype(mx.float32)
        for k in ("features", "margin", "cheap")
    } if arrays else {}


def objective(params, x, offset, target, weight):
    score = x @ params["w"] + offset
    logistic = mx.logaddexp(0.0, -target * score)
    return (weight * logistic).mean() + 0.01 * mx.sum(mx.square(params["w"]))


def release(arm):
    return RELEASE / ("verification-" + arm + ".safetensors")


def fit(arm, until):
    authorized()
    line = "generalist/verification-" + arm
    feature = DEST / "features" / arm / "corpus.json"
    identity = {
        "opportunity": digest(DEST / "opportunity.json"),
        "corpus": digest(PIN),
        "features": digest(feature),
        "trainer": digest(Path(__file__)),
    }
    with worker("fit", "fit-readout-" + arm, **allocation(arm, "fit")) as guard:
        rows, arrays = load_features(arm, "corpus")
        train = [i for i, r in enumerate(rows) if r["split"] == "train"]
        counts = Counter(rows[i]["label"] for i in train)
        y = mx.array([1.0 if r["prefer_B"] else -1.0 for r in rows])
        weight = mx.array(
            [len(train) / (len(counts) * counts[r["label"]]) for r in rows]
        )
        names = ("residual", "shortcut")
        inputs = {"residual": arrays["features"], "shortcut": arrays["cheap"]}
        offsets = {
            "residual": arrays["margin"],
            "shortcut": mx.zeros_like(arrays["margin"]),
        }
        heads = {k: {"w": mx.zeros(inputs[k].shape[1])} for k in names}
        opts = {k: optim.AdamW(learning_rate=3e-4) for k in names}
        criterion = mx.value_and_grad(objective)
        store = Store(root=STORE)
        try:
            history, start_epoch, restored = [], 0, None
            generations = store.generations(line)
            if generations:
                gen = generations[0]
                with TemporaryDirectory() as tmp:
                    folder = Path(tmp) / "restore"
                    store.materialize(gen["manifest"], folder)
                    state = read(folder / "state.json")
                    if state["identity"] != identity:
                        raise ValueError("Changed readout inputs")
                    history, start_epoch, restored = (
                        state["history"],
                        state["epoch"],
                        gen["manifest"],
                    )
                    for k in names:
                        heads[k] = mx.load(str(folder / (k + ".safetensors")))
                        opts[k].state = tree_unflatten(
                            list(
                                mx.load(
                                    str(folder / (k + "-optimizer.safetensors"))
                                ).items()
                            )
                        )
                        if int(opts[k].step) != start_epoch * math.ceil(
                            len(train) / 32
                        ):
                            raise ValueError("Optimizer restoration step differs")
            for epoch in range(start_epoch + 1, until + 1):
                order = list(train)
                random.Random(81671 + epoch).shuffle(order)
                sums = Counter()
                for i in range(0, len(order), 32):
                    guard()
                    batch = mx.array(order[i : i + 32])
                    for k in names:
                        loss, grad = criterion(
                            heads[k],
                            inputs[k][batch],
                            offsets[k][batch],
                            y[batch],
                            weight[batch],
                        )
                        grad, norm = optim.clip_grad_norm(grad, 1.0)
                        heads[k] = opts[k].apply_gradients(grad, heads[k])
                        mx.eval(loss, norm, heads[k], opts[k].state)
                        if not math.isfinite(float(loss) + float(norm)):
                            raise ValueError("Nonfinite readout update")
                        sums[k] += len(batch) * float(loss)
                history.append({k: v / len(train) for k, v in sums.items()})
                with TemporaryDirectory() as tmp:
                    folder = Path(tmp)
                    state = {
                        "epoch": epoch,
                        "identity": identity,
                        "history": history,
                        "resumed_manifest": restored,
                    }
                    save(folder / "state.json", state)
                    for k in names:
                        mx.save_safetensors(
                            str(folder / (k + ".safetensors")), heads[k]
                        )
                        mx.save_safetensors(
                            str(folder / (k + "-optimizer.safetensors")),
                            dict(tree_flatten(opts[k].state)),
                        )
                    store.publish_generation(
                        line, epoch, {f.name: f for f in folder.iterdir()}, state
                    )
            if until == 16 and len(history) == 16:
                out = release(arm)
                tmp = out.with_suffix(".tmp.safetensors")
                mx.save_safetensors(str(tmp), {k: heads[k]["w"] for k in names})
                tmp.replace(out)
                validated = {}
                for k in ("original", *names):
                    score = (
                        arrays["margin"]
                        if k == "original"
                        else inputs[k] @ heads[k]["w"] + offsets[k]
                    )
                    raw = score.tolist()
                    validated[k] = {}
                    for s in ("train", "validation"):
                        for c in sorted(counts):
                            ix = [
                                i
                                for i, r in enumerate(rows)
                                if r["label"] == c and r["split"] == s
                            ]
                            validated[k][s + "/" + c] = {
                                "n": len(ix),
                                "correct": sum(
                                    (raw[i] > 0) == rows[i]["prefer_B"] for i in ix
                                ),
                                "swapped_correct": sum(
                                    (-raw[i] > 0) != rows[i]["prefer_B"] for i in ix
                                ),
                                "ties": sum(raw[i] == 0 for i in ix),
                            }
                save(
                    out.with_suffix(".json"),
                    {
                        "identity": identity,
                        "generator": read(feature)["model"],
                        "sha256": digest(out),
                    },
                )
                save(
                    DEST / "fits" / (arm + ".json"),
                    {
                        "weights": digest(out),
                        "identity": identity,
                        "history": history,
                        "resume_from": restored,
                        "validations": validated,
                        "steps": int(opts["residual"].step),
                        "parameters": {k: heads[k]["w"].size for k in names},
                        "retained": [
                            (g["step"], g["manifest"]) for g in store.generations(line)
                        ],
                    },
                )
        finally:
            store.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=READERS)
    p.add_argument("--until", type=int, choices=(1, 16), default=16)
    a = p.parse_args()
    fit(a.arm, a.until)
