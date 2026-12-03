"""Native hybrid evidence and query schedules with independently owned visit histories."""

import os
import tempfile
import time
from pathlib import Path
import mlx.core as mx
from mlx.utils import tree_unflatten, tree_flatten
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import (
    ArraysCache,
    KVCache,
    save_prompt_cache,
    load_prompt_cache,
)
from mlx_lm.tuner.lora import LoRALinear
from .episodic import project
from .io import digest

ADAPTER_KEYS = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "linear_attn.in_proj_qkv",
    "linear_attn.out_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]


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


def install_adapter(text, gdn_type=None):
    text.freeze()
    for i, layer in enumerate(text.layers):
        if layer.is_linear and gdn_type is not None:
            object.__setattr__(layer.linear_attn, "__class__", gdn_type)
        if i in range(12, 16):
            replacements = [
                (key, LoRALinear.from_base(child, r=16, scale=2, dropout=0))
                for key, child in layer.named_modules()
                if key in ADAPTER_KEYS
            ]
            layer.update_modules(tree_unflatten(replacements))


def logits(text, ids, k, cache):
    h = hidden(text, mx.array([ids]), k, cache)
    return project(text, h)[:, -1:].astype(mx.float32)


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


def ask_steps(text, tokenizer, cache, writer, reader, question):
    """Carry only a generated station between independent reads of the same evidence."""
    from .data.rulebook import parse_request

    begin = time.monotonic()
    parsed = parse_request(question)
    if parsed is None:
        raise ValueError("expected an ordered signal request starting at a station")
    station, operations = parsed
    steps = []
    for operation in operations:
        prompt = f"Start at {station}. Apply {operation}. Where do you finish?\nFINAL:"
        ids = tokenizer.encode(prompt)
        result = ask(text, tokenizer, cache, writer, reader, ids)
        steps.append(dict(prompt=prompt, prompt_ids=ids, **result))
        station = result["pick"]
        if station not in tuple("ABCDEFGH"):
            break
    return dict(
        text=result["text"],
        ids=result["ids"],
        pick=station,
        stop=result["stop"],
        completed=len(steps) == len(operations) and station in tuple("ABCDEFGH"),
        steps=steps,
        seconds=time.monotonic() - begin,
    )


def command(args):
    from .v3.features import Frozen

    begin = time.monotonic()
    if args.state.suffix != ".safetensors":
        raise ValueError("use a .safetensors filename for a hybrid cache")
    f = Frozen(args.base)
    sha = digest(args.weights)
    install_adapter(f.text)
    tensors = mx.load(str(args.weights))
    expected = {k: v.shape for k, v in tree_flatten(f.text.trainable_parameters())}
    if {k: v.shape for k, v in tensors.items()} != expected:
        raise ValueError("expected a shared 12–15 R1 block adapter")
    f.text.load_weights(list(tensors.items()), strict=False)
    f.text.eval()
    loaded = time.monotonic()
    if args.operation == "write-state":
        ids = f.tokenizer.encode(args.document.read_text())
        if not ids:
            raise ValueError("empty evidence")
        c = write(f.text, ids, args.depth)
        sync_cache(c)
        prefilled = time.monotonic()
        args.state.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "format": "procedure-depth-1",
            "writer": str(args.depth),
            "weights": sha,
            "base": f.revision,
        }
        with tempfile.TemporaryDirectory(dir=args.state.parent) as tmp:
            path = Path(tmp) / "state.safetensors"
            save_prompt_cache(str(path), c, metadata)
            try:
                os.link(path, args.state)
            except FileExistsError:
                if digest(path) != digest(args.state):
                    raise ValueError("state path contains a different revision")
        return dict(
            revision=digest(args.state),
            writer=args.depth,
            write_seconds=prefilled - loaded,
            load_seconds=loaded - begin,
            save_seconds=time.monotonic() - prefilled,
            serialized_bytes=args.state.stat().st_size,
        )
    revision = digest(args.state)
    if args.expected_sha and revision != args.expected_sha:
        raise ValueError("wrong state revision")
    c, metadata = load_prompt_cache(str(args.state), return_metadata=True)
    if (
        metadata.get("format") != "procedure-depth-1"
        or metadata.get("weights") != sha
        or metadata.get("base") != f.revision
    ):
        raise ValueError("state belongs to another model")
    w = int(metadata["writer"])
    if w not in (1, 2) or len(c) != len(visits(w)):
        raise ValueError("invalid writer topology")
    sync_cache(c)
    restored = time.monotonic()
    ids = f.tokenizer.encode(args.question)
    if not ids:
        raise ValueError("empty question")
    prediction = (
        ask_steps(f.text, f.tokenizer, c, w, args.depth, args.question)
        if args.stepwise_signals
        else ask(f.text, f.tokenizer, c, w, args.depth, ids)
    )
    return dict(
        revision=revision,
        writer=w,
        reader=args.depth,
        load_seconds=loaded - begin,
        restore_seconds=restored - loaded,
        **prediction,
    )
