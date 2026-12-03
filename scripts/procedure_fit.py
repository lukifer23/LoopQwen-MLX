"""Native hybrid W-by-R experiment on paired dial revisions."""

import argparse
import math
import shutil
import tempfile
import time
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.cache import KVCache
from loopqwen.io import read, save, digest
from loopqwen.store import Store
from loopqwen.v3 import features
from scripts.middle_depth_budget import worker
from scripts.native_pair_probe import fingerprint
from scripts.routing_successor import install, hidden, new_cache, logits, visits
from scripts.loopqwen_n1_train import logits_of
from scripts.procedure_attempts import ROOT, OUT, BUDGET

SCHEDULES = ((1, 1), (2, 1), (1, 2), (2, 2))
STORE = Path("checkpoints/procedure-p1/store")
RELEASE = Path("adapters/procedure-p1")


def fork(text, cache, w, r):
    """Initialize query visit two from visit one only when evidence used one visit."""
    by_layer = {}
    for layer, c in zip(visits(w), cache, strict=True):
        by_layer.setdefault(layer, []).append(c)
    consumed = {}
    fresh = new_cache(text, r)
    for layer, c in zip(visits(r), fresh, strict=True):
        i = consumed.get(layer, 0)
        src = by_layer[layer][min(i, len(by_layer[layer]) - 1)]
        if isinstance(c, KVCache):
            k, v = src.keys_and_values()
            # Own bounded arrays in each fork, including at an allocation boundary.
            c.state = (mx.array(k), mx.array(v), src.offset)
        else:
            c.cache = [mx.array(a) for a in src.cache]
        consumed[layer] = i + 1
    return fresh


def write(text, ids, w, chunk=128):
    cache = new_cache(text, w)
    for i in range(0, len(ids), chunk):
        hidden(text, mx.array([ids[i : i + chunk]]), w, cache)
    return cache


def target_loss(text, doc, question, answer, w, r):
    c = fork(text, write(text, doc, w), w, r)
    h = hidden(text, mx.array([question + answer[:-1]]), r, c)
    logp = logits_of(text, h[:, len(question) - 1 :]).astype(mx.float32)
    return nn.losses.cross_entropy(logp, mx.array([answer])).mean()


def sync_cache(cache):
    mx.eval(
        [
            a
            for c in cache
            for a in (c.keys_and_values() if isinstance(c, KVCache) else c.cache)
        ]
    )


def ask(text, tok, cache, w, r, ids):
    start = time.monotonic()
    c = fork(text, cache, w, r)
    sync_cache(c)
    copied = time.monotonic()
    lg = logits(text, ids, r, c)
    mx.eval(lg)
    prefilled = time.monotonic()
    out = []
    stop = "length"
    for j in range(6):
        t = int(mx.argmax(lg))
        out.append(t)
        if t == tok.eos_token_id or "\n" in tok.decode(out):
            stop = "eos" if t == tok.eos_token_id else "newline"
            break
        if j < 5:
            lg = logits(text, [t], r, c)
    raw = tok.decode(out[:-1] if stop == "eos" else out)
    pick = raw.strip()
    return dict(
        text=raw,
        ids=out,
        stop=stop,
        pick=pick if pick in list("ABCDEFGH") + ["unknown"] else None,
        copy_seconds=copied - start,
        query_prefill_seconds=prefilled - copied,
        seconds=time.monotonic() - start,
    )


def qualify(f, guard):
    text, tok = f.text, f.tokenizer
    install(text)
    text.eval()
    # Real document exactly fills a chunk. The next tokens amend its contents.
    doc = tok.encode(read(ROOT / "development.json")[0]["documents"][0])
    query = tok.encode("Ash: advance 1.\nWhat is the final setting of Ash?\nAnswer:")
    controls = []
    for w, r in SCHEDULES:
        cache = write(text, doc, w, len(doc))
        sync_cache(cache)
        a = ask(text, tok, cache, w, r, query)
        ask(
            text,
            tok,
            cache,
            w,
            r,
            tok.encode("What is the final setting of Elm?\nAnswer:"),
        )
        b = ask(text, tok, cache, w, r, query)
        if a["ids"] != b["ids"]:
            raise ValueError("one fork changed its sibling")
        c = fork(text, cache, w, r)
        x = logits_of(text, hidden(text, mx.array([query]), r, c)).astype(mx.float32)
        ct = fork(text, write(text, doc, w, 1), w, r)
        y = mx.concatenate(
            [logits_of(text, hidden(text, mx.array([[t]]), r, ct)) for t in query],
            axis=1,
        ).astype(mx.float32)
        rms = lambda v: float(mx.sqrt(mx.mean(v * v)))
        err = rms(x - y) / rms(x)
        full = None
        if w == r:
            uninterrupted = logits_of(
                text, hidden(text, mx.array([doc + query]), r, new_cache(text, r))
            )[:, len(doc) :].astype(mx.float32)
            full = rms(x - uninterrupted) / rms(uninterrupted)
        offsets = [v.offset for v in c if isinstance(v, KVCache)]
        if (
            err > 0.05
            or (full is not None and full > 0.05)
            or set(offsets) != {len(doc) + len(query)}
        ):
            raise ValueError((w, r, err, full, offsets))
        controls.append(
            dict(
                w=w,
                r=r,
                doc=doc,
                query=query,
                offsets=offsets,
                chunk_vs_tokenwise=err,
                complete_forward_relative_rms=full,
                first=a,
                repeat=b,
            )
        )
        guard()
    save(OUT / "crossing-qualification.json", controls)


def fit(f, arm, until, guard, seed=62117):
    lineage = arm if seed == 62117 else f"{arm}-seed{seed}"
    if not (OUT / "crossing-qualification.json").is_file():
        raise ValueError("crossing not qualified")
    text, tok = f.text, f.tokenizer
    mx.random.seed(seed)
    install(text)
    text.train()
    init = fingerprint(text.trainable_parameters())
    opt = optim.AdamW(learning_rate=1e-4, weight_decay=0)
    opt.init(text.trainable_parameters())
    vg = nn.value_and_grad(text, target_loss)
    train = read(ROOT / "matched-training.json")
    identity = dict(
        initial=init,
        data=digest(ROOT / "matched-training.json"),
        config=digest(ROOT / "pilot.json"),
        revision=f.revision,
        arm=arm,
    )
    store = Store(root=STORE)
    line = "p1/" + lineage
    step = 0
    elapsed = 0
    if store.get_ref("lineages/" + line + "/latest"):
        gen = store.generations(line)[0]
        if not store.verify(gen["manifest"])["ok"]:
            raise ValueError(gen)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gen"
            store.materialize(gen["manifest"], path)
            state = read(path / "state.json")
            if state["identity"] != identity:
                raise ValueError("different training identity")
            text.load_weights(str(path / "adapter.safetensors"), strict=False)
            opt.state = tree_unflatten(
                list(mx.load(str(path / "optimizer.safetensors")).items())
            )
            step, elapsed = state["step"], state["update_seconds"]
            assert fingerprint(text.trainable_parameters()) == state["weights"]
    limit = None
    if arm == "twin" and until > 192:
        limit = read(RELEASE / "recurrent-192.json")["update_seconds"]
    records = []
    while step < until and (limit is None or elapsed < limit):
        row = train[step]
        w, r = SCHEDULES[step % 4] if arm == "recurrent" else (1, 1)
        p, q, a = [
            tok.encode(v)
            for v in (row["doc"], row["question"], " " + row["answer"] + "\n")
        ]
        mx.synchronize()
        start = time.monotonic()
        loss, grad = vg(text, p, q, a, w, r)
        grad, norm = optim.clip_grad_norm(grad, 1.0)
        opt.update(text, grad)
        mx.eval(loss, norm, text.trainable_parameters(), opt.state)
        sec = time.monotonic() - start
        if not all(math.isfinite(x) for x in (float(loss), float(norm))):
            raise ValueError("nonfinite update")
        step += 1
        elapsed += sec
        records.append(
            dict(
                step=step,
                id=row["id"],
                w=w,
                r=r,
                input_tokens=len(p) + len(q),
                target_tokens=len(a),
                loss=float(loss),
                grad_norm=float(norm),
                seconds=sec,
            )
        )
        if step % 48 == 0 or step == until or (limit is not None and elapsed >= limit):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                meta = dict(
                    identity=identity,
                    step=step,
                    update_seconds=elapsed,
                    weights=fingerprint(text.trainable_parameters()),
                )
                save(path / "state.json", meta)
                save(path / "records.json", records)
                mx.save_safetensors(
                    str(path / "adapter.safetensors"),
                    dict(tree_flatten(text.trainable_parameters())),
                )
                mx.save_safetensors(
                    str(path / "optimizer.safetensors"), dict(tree_flatten(opt.state))
                )
                pub = store.publish_generation(
                    line, step, {p.name: p for p in path.iterdir()}, meta
                )
                save(
                    OUT / "fit" / f"{lineage}-{step}.json",
                    dict(**meta, records=records, manifest=pub["manifest"]),
                )
                if step == 192 or (
                    limit is not None and (step == until or elapsed >= limit)
                ):
                    RELEASE.mkdir(parents=True, exist_ok=True)
                    tag = f"{lineage}-192" if step == 192 else "time-twin"
                    target = RELEASE / (tag + ".safetensors")
                    shutil.copyfile(path / "adapter.safetensors", target)
                    save(
                        RELEASE / (tag + ".json"),
                        dict(**meta, sha256=digest(target), manifest=pub["manifest"]),
                    )
            print(arm, step, elapsed, flush=True)
            records = []
        guard()


def evaluate(f, arm, guard, *, panel="development", directory="predictions"):
    text, tok = f.text, f.tokenizer
    schedules = SCHEDULES if arm.startswith("recurrent-") else [(1, 1)]
    if arm != "base":
        install(text)
        if arm == "r1-k1":
            weights = Path("adapters/routing-successor/k1.safetensors")
            expected = read(weights.parent / "release.json")["k1"]["sha"]
        else:
            weights = RELEASE / (arm + ".safetensors")
            expected = read(RELEASE / (arm + ".json"))["sha256"]
        if digest(weights) != expected:
            raise ValueError(weights)
        text.load_weights(str(weights), strict=False)
    text.eval()
    for world in read(ROOT / (panel + ".json")):
        file = OUT / directory / arm / (world["id"] + ".json")
        if file.exists():
            continue
        results = []
        for edition, doc in enumerate(world["documents"]):
            ids = tok.encode(doc)
            for w in sorted({w for w, r in schedules}):
                mx.synchronize()
                start = time.monotonic()
                cache = write(text, ids, w)
                sync_cache(cache)
                write_seconds = time.monotonic() - start
                for r in [r for writer, r in schedules if writer == w]:
                    for q, question in enumerate(world["questions"]):
                        qids = tok.encode(question)
                        p = ask(text, tok, cache, w, r, qids)
                        gold = world["answers"][edition][q]
                        results.append(
                            dict(
                                edition=edition,
                                question=q,
                                doc_ids=ids,
                                query_ids=qids,
                                gold=gold,
                                correct=p["pick"] == gold,
                                w=w,
                                r=r,
                                write_seconds=write_seconds,
                                **p,
                            )
                        )
                        guard()
        save(file, dict(id=world["id"], family=world["family"], results=results))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("qualify", "fit", "evaluate"))
    p.add_argument(
        "--arm",
        default="base",
        choices=(
            "base",
            "r1-k1",
            "twin",
            "recurrent",
            "recurrent-192",
            "twin-192",
            "time-twin",
        ),
    )
    p.add_argument("--until", type=int, default=192)
    a = p.parse_args()
    with worker("procedure", a.action + "-" + a.arm, root=OUT, budgets=BUDGET) as guard:
        f = features.Frozen()
        if a.action == "qualify":
            qualify(f, guard)
        elif a.action == "fit":
            if a.arm not in ("twin", "recurrent") or not 1 <= a.until <= 384:
                p.error("invalid fit arm or horizon")
            fit(f, a.arm, a.until, guard)
        else:
            evaluate(f, a.arm, guard)


if __name__ == "__main__":
    main()
