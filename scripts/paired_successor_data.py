"""A12 production curriculum and frozen recall manifests."""

import json
import random
from pathlib import Path
from loopqwen.export_runtime import load_export_tokenizer
from loopqwen.io import read
from loopqwen.v3 import native, features
from scripts import loopqwen_n1_train as train
from scripts.native_handoff_panel import identity

ROOT = Path("research/diagnostics/paired-successor")
OUT = Path("docs/measurements/paired-successor")
STORE = Path("checkpoints/paired-successor/store")
INIT = 41031
LIMITS = (100, 300, 650, 1000, 1500, 2000)


def stage(step):
    if step < 1:
        raise ValueError(step)
    return next(
        (i for i, limit in enumerate(LIMITS) if step <= limit), 4 + (step - 2001) % 3
    )


def episode(net, step, mb):
    index = stage(step)
    n, d = train.STAGES[index]
    rng = random.Random(f"A12:41033:{step}:{mb}")
    p, s, a = train.episode(net, rng, [n], digits=d)
    row = dict(
        step=step,
        mb=mb,
        stage=index,
        prefix=identity(p),
        suffix=identity(s),
        answer=a,
        length=[len(p), len(s)],
        loss_start=len(p) + len(s) - 1,
        loss_length=len(a),
        mixed="full" if mb % 2 else "carry",
    )
    return dict(id=identity(row), **row), (p, s, a)


def worlds(tag, n, count, encode):
    for i in range(count):
        rng = random.Random(f"A12:{tag}:{n}:{i}")
        a = native.recall_world(rng, n)
        b = [dict(x) for x in a]
        q = i % n
        while b[q]["code"] == a[q]["code"] or b[q]["code"] in [x["code"] for x in a]:
            b[q]["code"] = str(rng.randrange(1000, 10000))
        row = dict(
            split=tag,
            n=n,
            prefix=[encode(native.recall_prefix_pad(x)) for x in [a, b]],
            suffix=encode(native.recall_suffix(a[q]["name"])),
            gold=[a[q]["code"], b[q]["code"]],
            other=[x["code"] for j, x in enumerate(a) if j != q],
        )
        yield dict(id=tag + "-" + identity(row), **row)


def main():
    for i, end in enumerate(LIMITS):
        assert [stage(s) for s in [end - 1, end, end + 1]] == [
            i,
            i,
            i + 1 if i < 5 else 4,
        ]
    assert [stage(s) for s in range(2001, 5001)].count(6) == 1000
    assert [stage(s) for s in range(827, 840)] == [3] * 13
    tok = load_export_tokenizer(
        features.BASE,
        eos_token_ids=[
            read(features.BASE / "config.json")["text_config"]["eos_token_id"]
        ],
    )
    for tag, counts in {
        "drift": {6: 8},
        "confirmation": {6: 96, 12: 48, 24: 48},
        "conflict": {6: 8},
    }.items():
        (ROOT / (tag + ".jsonl")).write_text(
            "".join(
                json.dumps(x, separators=(",", ":")) + "\n"
                for n, c in counts.items()
                for x in worlds(tag, n, c, tok.encode)
            )
        )


if __name__ == "__main__":
    main()
