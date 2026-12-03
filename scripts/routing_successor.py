"""Full-document routing with shared weights and independent per-visit native caches."""

import argparse
import random
import re
import tempfile
import time
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.tuner.lora import LoRALinear
from loopqwen.io import read, save, digest
from loopqwen.store import Store
from loopqwen.v3 import features
from scripts import loopqwen_n1_train as train
from scripts.loopqwen_n1 import exemplars
from scripts.loopqwen_v21_qualify import relative
from scripts.middle_depth_budget import worker
from scripts.native_pair_probe import fingerprint, schema
from scripts.routing_successor_data import ROOT, OUT, rows, score

WORK = Path("checkpoints/routing-successor")
BUDGET = {"routing": 3600}


def visits(k):
    return list(range(12)) + list(range(12, 16)) * k + list(range(16, 24))


def new_cache(text, k):
    return [
        ArraysCache(size=2) if text.layers[i].is_linear else KVCache()
        for i in visits(k)
    ]


def hidden(text, ids, k, cache):
    m = text.model
    h = m.embed_tokens(ids)
    att = create_attention_mask(h, cache[m.fa_idx])
    ssm = create_ssm_mask(h, cache[m.ssm_idx])
    for v, i in enumerate(visits(k)):
        if i == 12:
            before = h
        layer = text.layers[i]
        h = layer(h, mask=ssm if layer.is_linear else att, cache=cache[v])
        if i == 15 and k > 1:
            h = before + (h - before) / k
    return m.norm(h)


def install(text):
    text.freeze()
    for i, layer in enumerate(text.layers):
        if layer.is_linear:
            object.__setattr__(layer.linear_attn, "__class__", train.CarryGDN)
        if i in range(12, 16):
            replacements = [
                (key, LoRALinear.from_base(child, r=16, scale=2, dropout=0))
                for key, child in layer.named_modules()
                if key in train.KEYS
            ]
            layer.update_modules(tree_unflatten(replacements))


def logits(text, ids, k, cache):
    h = hidden(text, mx.array([ids]), k, cache)
    return train.logits_of(text, h)[:, -1:].astype(mx.float32)


def decode(text, tok, prompt, k, mode, guard, *, sampler=None):
    ids = tok.encode(prompt)
    cache = new_cache(text, k)
    mx.synchronize()
    start = time.monotonic()
    # Exact chunks bound prefix-vocabulary and recurrent workspace.
    for i in range(0, len(ids), 128):
        lg = logits(text, ids[i : i + 128], k, cache)
        mx.eval(lg)
        guard()
    out = []
    ts = []
    stop = "length"
    budget = 12 if mode == "answer" else 48
    for j in range(budget):
        t = int(mx.argmax(lg[0, -1]) if sampler is None else sampler(lg[0, -1]))
        out.append(t)
        raw = tok.decode(out)
        ts.append(time.monotonic() - start)
        if t == tok.eos_token_id:
            stop = "eos"
            break
        if re.search(r"(?m)^FINAL:[^\n]*\n", raw) or "\n\n" in raw:
            stop = "newline"
            break
        if j + 1 < budget:
            lg = logits(text, [t], k, cache)
    clean = tok.decode(out[:-1] if stop == "eos" else out)
    return dict(
        text=clean,
        ids=out,
        times=ts,
        seconds=time.monotonic() - start,
        stop=stop,
        prompt_tokens=len(ids),
    )


def manifest(tag):
    expected = {
        Path(p).name: h
        for h, p in (
            line.split()
            for line in (
                ROOT / ("relabel.sha256" if tag == "relabel" else "manifests.sha256")
            )
            .read_text()
            .splitlines()
        )
    }
    assert digest(ROOT / (tag + ".jsonl")) == expected[tag + ".jsonl"]
    return rows(tag)


def eval_cases(text, tok, k, tag, slices, arm, guard, modes=("answer", "trace")):
    demos = {m: exemplars(m) for m in modes}
    for split, depth in slices:
        for r in manifest(split):
            if r["depth"] != depth:
                continue
            f = OUT / tag / arm / (r["id"] + ".json")
            if f.exists():
                continue
            result = {}
            for m in modes:
                pred = decode(text, tok, demos[m] + r["prompt"], k, m, guard)
                result[m] = dict(
                    **pred, **score(pred["text"], r["instance"]["nodes"], r["trace"])
                )
            save(
                f,
                dict(
                    id=r["id"],
                    group=r["group"],
                    depth=depth,
                    split=split,
                    gold=r["gold"],
                    variant=r["variant"],
                    results=result,
                ),
            )


def choose(folder="development"):
    rs = [read(f) for f in (OUT / folder / "base").glob("*.json")]
    assert len(rs) == len(manifest("development"))
    stats = {}
    for d in range(1, 5):
        sub = [r for r in rs if r["depth"] == d and r["variant"] == "original"]
        stats[d] = {
            m: sum(r["results"][m]["correct"] for r in sub) / len(sub)
            for m in ("answer", "trace")
        }
    choices = [
        d
        for d in [3, 2, 1]
        if 0.25 <= stats[d]["answer"] <= 0.8 and max(stats[d].values()) >= 0.5
    ]
    d = (
        choices[0]
        if choices
        else max(
            [1, 2, 3], key=lambda n: (stats[n]["answer"] < 1, max(stats[n].values()))
        )
    )
    save(
        OUT / ("band.json" if folder == "development" else "stock-band-check.json"),
        dict(depth=d, grid=stats, exploratory=not bool(choices)),
    )


def training_loss(text, p, a, k):
    ids = mx.array([p + a[:-1]])
    h = hidden(text, ids, k, new_cache(text, k))[:, len(p) - 1 :]
    lg = train.logits_of(text, h).astype(mx.float32)
    return nn.losses.cross_entropy(lg, mx.array([a])).mean()


def trainrow(tok, items, step):
    r = items[step - 1]
    mode = "trace" if step % 2 == 0 else "answer"
    ans = (
        ("Trace: " + " -> ".join(r["trace"]) + "\n" if mode == "trace" else "")
        + "FINAL: "
        + r["gold"]
        + "\n"
    )
    return tok.encode(r["prompt"]), tok.encode(ans), r["id"]


def qualify(text, tok, guard):
    ids = tok.encode(
        "The freight inspector sent the parcel from station A to station B, and then recorded where it finished."
    )
    stock = text(mx.array([ids]), cache=text.make_cache())
    mx.eval(stock)
    mx.random.seed(41051)
    install(text)
    text.eval()
    reports = []
    for k in (1, 2):
        full = train.logits_of(
            text, hidden(text, mx.array([ids]), k, new_cache(text, k))
        ).astype(mx.float32)
        mx.eval(full)
        if k == 1:
            assert float(mx.max(mx.abs(full - stock))) == 0
        for size in (1, 7):
            c = new_cache(text, k)
            parts = []
            for i in range(0, len(ids), size):
                parts.append(
                    train.logits_of(
                        text, hidden(text, mx.array([ids[i : i + size]]), k, c)
                    ).astype(mx.float32)
                )
            cached = mx.concatenate(parts, axis=1)
            delta = relative(cached, full)
            assert len(c) == len(set(map(id, c))) and delta["relative_rms"] < 0.05
            offsets = [x.offset for x in c if isinstance(x, KVCache)]
            assert all(x == len(ids) for x in offsets)
            reports.append(
                dict(
                    k=k,
                    chunk=size,
                    slots=len(c),
                    offsets=offsets,
                    last_top1_equal=int(mx.argmax(cached[0, -1]))
                    == int(mx.argmax(full[0, -1])),
                    **delta,
                )
            )
            guard()
    text.train()
    source = read(OUT / "band.json")["depth"]
    items = [r for r in manifest("training") if r["depth"] == source]
    results = []
    for k in (1, 2):
        vg = nn.value_and_grad(text, training_loss)
        p, a, _ = trainrow(tok, items, k)
        start = time.monotonic()
        loss, g = vg(text, p, a, k)
        mx.eval(loss, g)
        norms = {name: float(mx.linalg.norm(v)) for name, v in tree_flatten(g)}
        assert all(np.isfinite(list(norms.values()))) and all(
            v > 0 for n, v in norms.items() if n.endswith("lora_b")
        )
        results.append(
            dict(k=k, seconds=time.monotonic() - start, loss=float(loss), norms=norms)
        )
    save(
        OUT / "qualification.json",
        dict(
            caches=reports,
            gradients=results,
            trainables=sum(
                v.size for _, v in tree_flatten(text.trainable_parameters())
            ),
            init=fingerprint(text.trainable_parameters()),
            visits={k: visits(k) for k in (1, 2)},
        ),
    )


def price(text, tok, k, guard):
    mx.random.seed(41051)
    install(text)
    text.train()
    opt = optim.AdamW(learning_rate=1e-5, weight_decay=0)
    rows = [
        r
        for r in manifest("development")
        if r["depth"] == read(OUT / "band.json")["depth"]
    ]
    vg = nn.value_and_grad(text, training_loss)
    times = []
    for step in range(1, 9):
        p, a, _ = trainrow(tok, rows, step)
        mx.synchronize()
        start = time.monotonic()
        loss, g = vg(text, p, a, k)
        g, norm = optim.clip_grad_norm(g, 1)
        opt.update(text, g)
        mx.eval(loss, norm, text.trainable_parameters(), opt.state)
        times.append(time.monotonic() - start)
        guard(force=True)
    save(
        OUT / f"price-k{k}.json",
        {"times": times, "step": 8, "peak": mx.get_peak_memory()},
    )


def fit(text, tok, k, guard):
    cfg = read(ROOT / "pilot.json")
    mx.random.seed(41051)
    install(text)
    text.train()
    opt = optim.AdamW(learning_rate=1e-5, weight_decay=0)
    opt.init(text.trainable_parameters())
    initial = fingerprint(text.trainable_parameters())
    assert initial == read(OUT / "qualification.json")["init"]
    d = read(OUT / "band.json")["depth"]
    items = [r for r in manifest("training") if r["depth"] == d]
    random.Random(41053).shuffle(items)
    store = Store(root=WORK / "store")
    line = f"r1/k{k}"
    begin = 0
    if store.get_ref("lineages/" + line + "/latest"):
        gen = store.generations(line)[0]
        assert store.verify(gen["manifest"])["ok"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gen"
            store.materialize(gen["manifest"], path)
            begin = read(path / "state.json")["step"]
            text.load_weights(
                list(mx.load(str(path / "adapter.safetensors")).items()), strict=False
            )
            opt.state = tree_unflatten(
                list(mx.load(str(path / "optimizer.safetensors")).items())
            )
    vg = nn.value_and_grad(text, training_loss)
    records = []
    for step in range(begin + 1, cfg["updates"] + 1):
        p, a, item = trainrow(tok, items, step)
        guard()
        start = time.monotonic()
        loss, g = vg(text, p, a, k)
        g, norm = optim.clip_grad_norm(g, 1)
        opt.update(text, g)
        mx.eval(loss, norm, text.trainable_parameters(), opt.state)
        assert np.isfinite(float(loss)) and np.isfinite(float(norm))
        records.append(
            dict(
                step=step,
                id=item,
                loss=float(loss),
                norm=float(norm),
                seconds=time.monotonic() - start,
            )
        )
        if step % 25 == 0 or step == cfg["updates"]:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                st = dict(
                    step=step,
                    k=k,
                    init=initial,
                    adapter=fingerprint(text.trainable_parameters()),
                    config=digest(ROOT / "pilot.json"),
                )
                assert st["adapter"] != initial
                save(path / "state.json", st)
                mx.save_safetensors(
                    str(path / "adapter.safetensors"),
                    dict(tree_flatten(text.trainable_parameters())),
                )
                mx.save_safetensors(
                    str(path / "optimizer.safetensors"), dict(tree_flatten(opt.state))
                )
                result = store.publish_generation(
                    line, step, {p.name: p for p in path.iterdir()}, st
                )
            save(
                OUT / "fit" / f"k{k}-{step:03d}.json",
                dict(records=records, manifest=result["manifest"], **st),
            )
            print(f"routing k{k} {step}", flush=True)
            records = []


def verify_fitted_cache(text, tok, k, arm):
    text.eval()
    r = next(
        r
        for r in manifest("development")
        if r["depth"] == read(OUT / "band.json")["depth"]
    )
    ids = tok.encode(r["prompt"])
    full = logits(text, ids, k, new_cache(text, k))
    mx.eval(full)
    checks = []
    hidden_doc = hidden(text, mx.array([ids]), k, new_cache(text, k))
    shortcut = train.logits_of(text, hidden_doc[:, -1:]).astype(mx.float32)
    head_difference = relative(shortcut, full)
    if k == 1:
        stock = text(mx.array([ids]), cache=text.make_cache())[:, -1:].astype(
            mx.float32
        )
        assert float(mx.abs(stock - full).max()) == 0
    for chunk in (1, 13):
        cache = new_cache(text, k)
        for i in range(0, len(ids), chunk):
            cached = logits(text, ids[i : i + chunk], k, cache)
            mx.eval(cached)
        delta = relative(cached, full)
        assert delta["relative_rms"] < 0.05
        checks.append(
            {
                "chunk": chunk,
                "greedy_equal": int(mx.argmax(full)) == int(mx.argmax(cached)),
                **delta,
            }
        )
    save(
        OUT / "trained-cache" / (arm + ".json"),
        {
            "item": r["id"],
            "length": len(ids),
            "k": k,
            "checks": checks,
            "last_only_vs_full_head": head_difference,
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "action",
        choices=[
            "development",
            "qualify",
            "price",
            "fit",
            "evaluate",
            "stock-development",
        ],
    )
    ap.add_argument("--arm", choices=["base", "k1", "k2", "k2-off"], default="base")
    a = ap.parse_args()
    with worker("routing", a.action + "-" + a.arm, root=OUT, budgets=BUDGET) as guard:
        f = features.Frozen()
        text, tok = f.text, f.tokenizer
        if a.action in ("development", "stock-development"):
            text.eval()
            eval_cases(
                text,
                tok,
                1,
                "stock-development",
                [("development", i) for i in range(1, 5)],
                "base",
                guard,
            )
            choose("stock-development")
            if not (OUT / "band.json").exists():
                raise ValueError(
                    "The original band selection is archived. Score the fixed development grid only."
                )
            return
        if a.action == "qualify":
            qualify(text, tok, guard)
            return
        if a.action == "price":
            price(text, tok, int(a.arm[1]), guard)
            return
        if a.action == "fit":
            fit(text, tok, int(a.arm[1]), guard)
            return
        k = 2 if a.arm == "k2" else 1
        if a.arm != "base":
            mx.random.seed(41051)
            install(text)
            store = Store(root=WORK / "store")
            line = "r1/" + a.arm[:2]
            g = store.generations(line)[0]
            assert (
                g["step"] == read(ROOT / "pilot.json")["updates"]
                and store.verify(g["manifest"])["ok"]
            )
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "gen"
                store.materialize(g["manifest"], p)
                text.load_weights(
                    list(mx.load(str(p / "adapter.safetensors")).items()), strict=False
                )
                assert (
                    fingerprint(text.trainable_parameters())
                    == read(p / "state.json")["adapter"]
                )
        if a.arm != "base":
            verify_fitted_cache(text, tok, k, a.arm)
        d = read(OUT / "band.json")["depth"]
        text.eval()
        eval_cases(
            text,
            tok,
            k,
            "stock-confirmation",
            [("primary", d), ("unseen", d + 1), ("wording", d)],
            a.arm,
            guard,
            ("answer",) if a.arm == "k2-off" else ("answer", "trace"),
        )

        eval_cases(
            text, tok, k, "stock-relabel", [("relabel", d)], a.arm, guard, ("answer",)
        )


if __name__ == "__main__":
    main()
