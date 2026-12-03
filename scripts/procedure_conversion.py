"""Two-exit, input-injected conversion on the native hybrid Qwen decoder."""

import argparse
import math
import tempfile
import time
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from loopqwen.io import digest, save, read
from loopqwen.store import Store
from loopqwen.v3 import features
from scripts.procedure_attempts import ROOT, OUT, BUDGET
from scripts.procedure_fit import STORE, RELEASE
from scripts.middle_depth_budget import worker
from scripts.native_pair_probe import fingerprint
from scripts.routing_successor import install, new_cache, training_loss
from scripts.loopqwen_n1_train import logits_of

ARMS = ("ordinary", "half", "mix")


def exits(text, ids, cache, *, both=False, exact=False):
    m = text.model
    h = m.embed_tokens(ids)
    att = create_attention_mask(h, cache[m.fa_idx])
    ssm = create_ssm_mask(h, cache[m.ssm_idx])

    def layers(h, start, end, states):
        for layer, c in zip(text.layers[start:end], states, strict=True):
            h = layer(h, mask=ssm if layer.is_linear else att, cache=c)
        return h

    block_input = layers(h, 0, 12, cache[:12])
    first = layers(block_input, 12, 16, cache[12:16])
    alpha = mx.sigmoid(text.injection).astype(first.dtype)
    second = layers(
        block_input if exact else alpha * block_input + (1 - alpha) * first,
        12,
        16,
        cache[16:20],
    )
    final = m.norm(layers(second, 16, 24, cache[20:]))
    if both:
        # The training-only auxiliary coda receives its own empty buffers for this full forward.
        return m.norm(layers(first, 16, 24, new_cache(text, 1)[16:])), final
    return final


def loss_fn(text, p, a):
    ids = mx.array([p + a[:-1]])
    old, new = exits(text, ids, new_cache(text, 2), both=True)
    target = mx.array([a])

    def ce(h):
        return nn.losses.cross_entropy(
            logits_of(text, h[:, len(p) - 1 :]).astype(mx.float32), target
        ).mean()

    return 0.025 * ce(old) + 0.975 * ce(new)


def prepare(text, arm):
    mx.random.seed(62721)
    install(text)
    if arm == "mix":
        text.injection = mx.array(4.6)


def fit(f, arm, guard):
    text = f.text
    prepare(text, arm)
    initial = fingerprint(text.trainable_parameters())
    text.eval()
    rows = read(ROOT / "conversion-training.json")
    ids = mx.array([rows[0]["p"]])
    stock = text(ids, cache=text.make_cache())
    if arm == "mix":
        exact = logits_of(text, exits(text, ids, new_cache(text, 2), exact=True))
        native = logits_of(text, exits(text, ids, new_cache(text, 2)))
        diff = float(mx.abs(exact - stock).max())
        if diff != 0:
            raise ValueError(f"uncorrected identity changes logits {diff}")
        delta = native.astype(mx.float32) - stock.astype(mx.float32)
        save(
            OUT / "conversion-qualification.json",
            dict(
                identity_max=diff,
                sigmoid=float(mx.sigmoid(text.injection)),
                initial_relative_rms=float(
                    mx.sqrt(mx.mean(delta**2) / mx.mean(stock.astype(mx.float32) ** 2))
                ),
                final_top1_equal=int(mx.argmax(native[0, -1]))
                == int(mx.argmax(stock[0, -1])),
            ),
        )
    text.train()
    objective = (
        loss_fn
        if arm == "mix"
        else lambda text, p, a: training_loss(text, p, a, 1 if arm == "ordinary" else 2)
    )
    vg = nn.value_and_grad(text, objective)
    opt = optim.AdamW(learning_rate=1e-4, weight_decay=0)
    opt.init(text.trainable_parameters())
    line = "p1/conversion-" + arm
    store = Store(root=STORE)
    identity = dict(
        arm=arm,
        init=initial,
        revision=f.revision,
        data=digest(ROOT / "conversion-training.json"),
        registration=digest(ROOT / "transfer-pilot.json"),
    )
    step = 0
    duration = 0.0
    if store.get_ref("lineages/" + line + "/latest"):
        gen = store.generations(line)[0]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "gen"
            store.materialize(gen["manifest"], p)
            meta = read(p / "state.json")
            if identity != meta["identity"]:
                raise ValueError("changed fit identity")
            opt.state = tree_unflatten(
                list(mx.load(str(p / "optimizer.safetensors")).items())
            )
            text.load_weights(str(p / "adapter.safetensors"), strict=False)
            step, duration = meta["step"], meta["seconds"]
    records = []
    while step < len(rows):
        row = rows[step]
        mx.synchronize()
        start = time.perf_counter()
        loss, g = vg(text, row["p"], row["a"])
        g, norm = optim.clip_grad_norm(g, 1)
        opt.update(text, g)
        mx.eval(loss, norm, text.trainable_parameters(), opt.state)
        dt = time.perf_counter() - start
        step += 1
        duration += dt
        if duration > 800 or not all(math.isfinite(float(x)) for x in (loss, norm)):
            raise ValueError("fit budget or nonfinite training update")
        records.append(
            dict(
                step=step,
                id=row["id"],
                family=row["family"],
                loss=float(loss),
                seconds=dt,
                target_tokens=len(row["a"]),
                norm=float(norm),
            )
        )
        if step % 96 == 0:
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp)
                meta = dict(identity=identity, step=step, seconds=duration)
                save(p / "state.json", meta)
                mx.save_safetensors(
                    str(p / "adapter.safetensors"),
                    dict(tree_flatten(text.trainable_parameters())),
                )
                mx.save_safetensors(
                    str(p / "optimizer.safetensors"), dict(tree_flatten(opt.state))
                )
                pub = store.publish_generation(
                    line, step, {x.name: x for x in p.iterdir()}, meta
                )
                save(
                    OUT / "conversion" / f"{arm}-{step}.json",
                    dict(**meta, records=records, manifest=pub["manifest"]),
                )
                if step == len(rows):
                    import shutil

                    target = RELEASE / ("conversion-" + arm + ".safetensors")
                    shutil.copyfile(p / "adapter.safetensors", target)
                    save(
                        target.with_suffix(".json"),
                        dict(**meta, sha256=digest(target), manifest=pub["manifest"]),
                    )
            records = []
            print(arm, step, duration, flush=True)
        guard()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=ARMS)
    a = p.parse_args()
    with worker("procedure", "conversion-" + a.arm, root=OUT, budgets=BUDGET) as guard:
        fit(features.Frozen(), a.arm, guard)
