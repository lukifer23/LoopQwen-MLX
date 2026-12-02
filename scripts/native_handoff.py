"""A10 native hybrid memory experiment. Run each subcommand in a separate process."""

import argparse
import json
import re
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx
import psutil
from mlx.utils import tree_flatten

from loopqwen.io import digest, read, save
from loopqwen.v3 import features, native
from scripts import loopqwen_n1_train as train
from scripts.middle_depth_budget import sample, worker
from scripts.native_handoff_panel import PANEL, identity

OUT = Path("docs/measurements/native-handoff")
ADAPTER = Path("adapters/native-handoff/n1-05000.safetensors")
SHA = "643e56d8235ab67a7224b588e67e7e7258eeda12c49813811a73eb9ea7033486"
PANEL_SHA = "3c6a5896316019f5d735c9fea441689c90d424bb0f3508b84c9e7e4625e12fed"
LABELS = ("base", "tuned")


def rows():
    if digest(PANEL) != PANEL_SHA:
        raise ValueError("panel identity")
    for line in PANEL.read_text().splitlines():
        row = json.loads(line)
        if row["id"] != row["split"] + "-" + identity(
            {k: v for k, v in row.items() if k != "id"}
        ):
            raise ValueError("item identity")
        yield row


def load_weights(text):
    if digest(ADAPTER) != SHA:
        raise ValueError("n1 adapter identity")
    train.install(text)
    text.eval()
    initial = dict(tree_flatten(text.trainable_parameters()))
    trained = mx.load(str(ADAPTER))
    if {k: (v.shape, v.dtype) for k, v in initial.items()} != {
        k: (v.shape, v.dtype) for k, v in trained.items()
    }:
        raise ValueError("adapter schema mismatch")
    mx.eval(initial, trained)
    return {"base": initial, "tuned": trained}


def strict(text):
    answer = re.fullmatch(r"[ \t]*([0-9]{4})[ \t]*", text)
    codes = set(re.findall(r"(?<![0-9])[0-9]{4}(?![0-9])", text))
    return {
        "answer": answer.group(1) if answer else None,
        "malformed": answer is None,
        "conflicting": len(codes) > 1,
    }


def generate(net, cache, logits):
    ids = []
    stop = "length"
    for index in range(8):
        t = int(mx.argmax(logits[0]))
        ids.append(t)
        if t in net.eos:
            stop = "eos" if t == net.tok.eos_token_id else "newline"
            break
        if index < 7:
            logits = net.feed([t], cache)
    raw = net.tok.decode(ids if stop == "length" else ids[:-1])
    return dict(
        token_ids=ids,
        text=raw,
        decoded_with_stop=net.tok.decode(ids),
        stop=stop,
        **strict(raw),
    )


def logprob(net, snap, suffix, code):
    ids = net.ids(" " + code)
    tokens = mx.array([suffix + ids[:-1]], mx.int32)
    h = net.text.model(tokens, cache=net.restore(snap))[:, len(suffix) - 1 :]
    logits = train.logits_of(net.text, h).astype(mx.float32)
    target = mx.take_along_axis(logits, mx.array([ids])[..., None], axis=-1)[..., 0]
    return float((target - mx.logsumexp(logits, axis=-1)).sum())


@contextmanager
def timed(times, name):
    mx.synchronize()
    start = time.perf_counter()
    yield
    mx.synchronize()
    times[name] += time.perf_counter() - start


def write_prefix(net, tokens, times):
    cache = net.new_cache()
    with timed(times, "prefix"):
        net.feed(tokens, cache)
    with timed(times, "snapshot"):
        return net.snapshot(cache)


def prediction(net, snap, suffix, times):
    with timed(times, "restore"):
        cache = net.restore(snap)
    with timed(times, "suffix"):
        logits = net.feed(suffix, cache)
    with timed(times, "decode_and_parse"):
        return generate(net, cache, logits)


def partial(own, donor, index):
    return [
        (kind, [d[1][j] if j == index else v for j, v in enumerate(data[0])])
        if kind == "gdn"
        else (kind, *data)
        for (kind, *data), d in zip(own, donor)
    ]


def endpoints(net, empty, row, times):
    return [
        prediction(
            net,
            net.mix(write_prefix(net, ids, times), empty),
            row["suffix_ids"][0],
            times,
        )
        for ids in row["prefix_ids"]
    ]


def evaluate(net, weights, empty, row, guard):
    out = []
    times = defaultdict(float)
    snaps = {}

    def switch(arm):
        net.text.load_weights(list(weights[arm].items()), strict=False)

    for writer in LABELS:
        switch(writer)
        snaps[writer] = [write_prefix(net, ids, times) for ids in row["prefix_ids"]]
        guard()
    for reader in LABELS:
        switch(reader)
        for member in (0, 1):
            own, donor = snaps[reader][member], snaps[reader][1 - member]
            state = {
                f"{writer}_writer": net.mix(snaps[writer][member], empty)
                for writer in LABELS
            }
            state.update(
                full=own,
                conflict=net.mix(donor, own),
                kv_only=net.mix(empty, own),
                conv_swap=partial(own, donor, 0),
                recurrent_swap=partial(own, donor, 1),
                empty=empty,
            )
            for query, suffix in enumerate(row["suffix_ids"]):
                for condition, snap in state.items():
                    if query and condition not in ("full", "conflict"):
                        continue
                    if member and condition == "empty":
                        pred = next(
                            x["prediction"]
                            for x in out
                            if x["reader"] == reader and x["condition"] == "empty"
                        )
                    else:
                        pred = prediction(net, snap, suffix, times)
                    scores = {}
                    with timed(times, "forced_scores"):
                        if query == 0:
                            scores = {
                                code: logprob(net, snap, suffix, code)
                                for code in row["gold"]
                            }
                    gold = row["gold"][member] if not query else row["untouched_gold"]
                    out.append(
                        {
                            "reader": reader,
                            "member": member,
                            "query": query,
                            "condition": condition,
                            "gold": gold,
                            "forced_logp": scores,
                            "prediction": pred,
                            "exact": pred["answer"] == gold,
                            "digits": sum(
                                a == b for a, b in zip(pred["answer"] or "", gold)
                            ),
                        }
                    )
                    guard()
    return {
        "id": row["id"],
        "n": row["n"],
        "adapter": SHA,
        "rows": out,
        "seconds": dict(times),
        "host_rss": psutil.Process().memory_info().rss,
        "memory": sample(),
        "cached": mx.get_cache_memory(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "mode",
        choices=["clean-base", "clean-tuned", "qualify", "matrix", "example", "alias"],
    )
    args = ap.parse_args()
    with worker(
        "diagnostic", args.mode, root=OUT, budgets={"diagnostic": 2700}
    ) as guard:
        mx.random.seed(20261202)
        net = native.Native(features.Frozen())
        empty = train.empty_snapshot(net)
        dev = next(rows())
        if args.mode.startswith("clean-"):
            arm = args.mode.removeprefix("clean-")
            if arm == "tuned":
                weights = load_weights(net.text)
                net.text.load_weights(list(weights[arm].items()), strict=False)
            save(
                OUT / f"{args.mode}.json",
                endpoints(net, empty, dev, defaultdict(float)),
            )
            return
        weights = load_weights(net.text)
        if args.mode == "qualify":
            from scripts.native_handoff_qualification import qualify

            qualify(net, weights, empty, dev, guard)
            return
        if args.mode == "example":
            net.text.load_weights(list(weights["tuned"].items()), strict=False)
            print(json.dumps(endpoints(net, empty, dev, defaultdict(float))))
            return
        if args.mode == "alias":
            from scripts.native_handoff_qualification import alias

            alias(net, weights, empty, guard)
            return
        receipt = read(OUT / "qualification.json")
        if not receipt["switch_exact"]:
            raise ValueError("clean endpoints disagree")
        for row in rows():
            if row["split"] == "development":
                continue
            path = OUT / "groups" / (row["id"] + ".json")
            if path.exists():
                prior = read(path)
                if (
                    prior["id"] != row["id"]
                    or prior["adapter"] != SHA
                    or len(prior["rows"]) != 40
                ):
                    raise ValueError(f"invalid group: {path}")
                continue
            guard(force=True)
            result = evaluate(net, weights, empty, row, guard)
            save(path, result)
            print(row["id"][:28], sum(result["seconds"].values()), flush=True)


if __name__ == "__main__":
    main()
