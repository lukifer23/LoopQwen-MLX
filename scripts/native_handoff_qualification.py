"""Measured path comparisons for A10, exclusively on development inputs."""

import random
from collections import defaultdict
from statistics import median

import mlx.core as mx
from mlx import nn

from loopqwen.io import read, save
from loopqwen.v3 import native
from scripts import loopqwen_n1_train as train
from scripts.native_handoff import OUT, endpoints, prediction, rows, timed, write_prefix


def error(a, b):
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))))


def comparison(a, b, target):
    def nll(x):
        x = x.astype(mx.float32)
        return float(mx.logsumexp(x) - x[0, target])

    return {
        "max_abs": error(a, b),
        "greedy_equal": int(mx.argmax(a)) == int(mx.argmax(b)),
        "reference_nll": nll(a),
        "comparison_nll": nll(b),
    }


def states(a, b):
    parts = defaultdict(list)
    for x, y in zip(a, b):
        if x[0] == "gdn":
            parts["conv"].append(error(x[1][0], y[1][0]))
            parts["recurrent"].append(error(x[1][1], y[1][1]))
        else:
            assert x[1].shape == y[1].shape
            parts["offset"].append(x[1].shape[2])
            parts["kv"].append(max(error(x[1], y[1]), error(x[2], y[2])))
    return {k: max(v) for k, v in parts.items()}


def qualify(net, weights, empty, dev, guard):
    receipt = {"paths": [], "switch": {}}
    for arm in ("base", "tuned", "base"):
        net.text.load_weights(list(weights[arm].items()), strict=False)
        measured = endpoints(net, empty, dev, defaultdict(float))
        receipt["switch"][arm] = measured == read(OUT / f"clean-{arm}.json")
        if not receipt["switch"][arm]:
            raise ValueError(f"sequential switch changed {arm}")
    receipt["switch_exact"] = all(receipt["switch"].values())
    for arm in ("base", "tuned"):
        net.text.load_weights(list(weights[arm].items()), strict=False)
        for n in (3, 24):
            world = native.recall_world(random.Random(20261203 + n), n)
            p = net.ids(native.recall_prefix_pad(world))
            s = net.ids(native.recall_suffix(world[1]["name"]))
            ans = net.ids(" " + world[1]["code"])
            c = net.new_cache()
            direct = net.feed(p + s, c)
            direct_state = net.snapshot(c)
            c = net.new_cache()
            net.feed(p, c)
            snap = net.snapshot(c)
            live = net.feed(s, c)
            after = net.snapshot(c)
            restored = net.feed(s, net.restore(snap))
            c = net.restore(snap)
            for token in s:
                tokenwise = net.feed([token], c)
            stock_state = net.snapshot(c)
            c = net.new_cache()
            net.text.train()
            custom = net.feed(p + s, c)
            custom_state = net.snapshot(c)
            train_loss = float(train.carry_loss(net.text, p, s, ans))
            net.text.eval()
            eval_loss = float(train.carry_loss(net.text, p, s, ans))
            proj = {"full": [], "last": []}
            logits = {}
            for i in range(5):
                for mode in ("full", "last") if i % 2 == 0 else ("last", "full"):
                    times = defaultdict(float)
                    with timed(times, mode):
                        h = net.text.model(mx.array([p + s]), cache=net.new_cache())
                        logits[mode] = train.logits_of(
                            net.text, h if mode == "full" else h[:, -1:]
                        )[:, -1]
                        mx.eval(logits[mode])
                    proj[mode].append(times[mode])
            row = {
                "arm": arm,
                "n": n,
                "length": len(p + s),
                "direct_split": comparison(direct, live, ans[0]),
                "restored": comparison(live, restored, ans[0]),
                "tokenwise": comparison(live, tokenwise, ans[0]),
                "custom": comparison(direct, custom, ans[0]),
                "carry_answer_nll": [eval_loss, train_loss],
                "direct_split_states": states(direct_state, after),
                "tokenwise_states": states(after, stock_state),
                "custom_states": states(direct_state, custom_state),
                "projection": comparison(logits["full"], logits["last"], ans[0]),
                "projection_seconds": proj,
            }
            receipt["paths"].append(row)
            guard()
    # Recreate the archived probe exactly with the original zero LoRA path.
    net.text.load_weights(list(weights["base"].items()), strict=False)
    ids = net.ids(
        native.recall_prefix(native.recall_world(random.Random(1), 6))
        + native.recall_suffix("Unit 10")
    )
    a = net.feed(ids, net.new_cache())
    net.text.train()
    b = net.feed(ids, net.new_cache())
    h = net.text.model(mx.array([ids]), cache=net.new_cache())
    receipt["archived_probe"] = {
        "same_projection": error(a, b),
        "historical_last_projection": error(
            a, train.logits_of(net.text, h[:, -1:])[:, 0]
        ),
    }
    # Differentiate the suffix-only loss w.r.t. actual prefix embeddings. Only GDN crosses.
    tokens = mx.array([dev["prefix_ids"][0]])
    embeds = net.text.model.embed_tokens(tokens)
    s = dev["suffix_ids"][0]
    targets = net.ids(" " + dev["gold"][0])

    def loss(x):
        prefix = net.new_cache()
        net.text.model(tokens, cache=prefix, input_embeddings=x)
        c = net.new_cache()
        for i in net.gdn:
            c[i].cache = prefix[i].cache
        h = net.text.model(mx.array([s + targets[:-1]]), cache=c)[:, len(s) - 1 :]
        return nn.losses.cross_entropy(
            train.logits_of(net.text, h).astype(mx.float32), mx.array([targets])
        ).mean()

    grad = mx.grad(loss)(embeds)
    receipt["prefix_gradient_l2"] = float(mx.linalg.norm(grad.astype(mx.float32)))
    assert 0 < receipt["prefix_gradient_l2"] < float("inf")
    net.text.eval()
    save(OUT / "qualification.json", receipt)


def alias(net, weights, empty, guard):
    net.text.load_weights(list(weights["tuned"].items()), strict=False)
    runs = []
    for i in range(4):
        for dedup in (False, True) if i % 2 == 0 else (True, False):
            records = []
            times = defaultdict(float)
            calls = 0
            with timed(times, "total"):
                for row in rows():
                    if row["split"] != "development":
                        continue
                    snaps = [
                        net.mix(write_prefix(net, ids, times), empty)
                        for ids in row["prefix_ids"]
                    ]
                    suffix = row["suffix_ids"][0]
                    own = [prediction(net, x, suffix, times) for x in snaps]
                    donor = (
                        own[::-1]
                        if dedup
                        else [prediction(net, x, suffix, times) for x in snaps[::-1]]
                    )
                    assert donor == own[::-1]
                    calls += 2 if dedup else 4
                    records.append([own, donor])
                    guard()
            runs.append(
                {
                    "dedup": dedup,
                    "calls": calls,
                    "seconds": dict(times),
                    "records": records,
                }
            )
    assert all(r["records"] == runs[0]["records"] for r in runs)
    save(
        OUT / "aliases.json",
        {
            "runs": runs,
            "warm_median": {
                str(flag): median(
                    r["seconds"]["total"] for r in runs[2:] if r["dedup"] == flag
                )
                for flag in (False, True)
            },
        },
    )
