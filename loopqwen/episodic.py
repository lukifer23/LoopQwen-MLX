"""Query-independent, BF16 episodic slots for the pinned hybrid decoder."""

import os
from pathlib import Path
import tempfile
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from .io import digest

SLOTS = 16
WIDTH = 128
CHUNK = 32


class EpisodicWriter(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.seed = mx.random.normal((SLOTS, WIDTH)) * 0.02
        self.key_projection = nn.Linear(hidden_size, WIDTH, bias=False)
        self.value_projection = nn.Linear(hidden_size, WIDTH, bias=False)
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.transition = nn.Linear(WIDTH, WIDTH, bias=False)
        self.expand = nn.Linear(WIDTH, hidden_size, bias=False)
        self.norm = nn.LayerNorm(WIDTH)
        self.gate = mx.zeros((WIDTH,))

    def __call__(self, chunks, updates=1, bank=None):
        bank = self.seed if bank is None else bank
        for rows in chunks:
            k = self.key_projection(rows)
            v = self.value_projection(rows)
            for _ in range(updates):
                q = self.query(self.norm(bank))
                attention = mx.softmax(q @ k.T * WIDTH**-0.5, axis=-1, precise=True)
                bank = bank + mx.sigmoid(self.gate) * self.transition(attention @ v)
                bank = bank.astype(mx.bfloat16)
        return bank


def middle_rows(text, ids, *, cache=None):
    """Consume each real token once through layers 0..11 with per-layer history."""
    if not ids:
        raise ValueError("empty evidence")
    cache = text.make_cache() if cache is None else cache
    m = text.model
    rows = []
    for start in range(0, len(ids), CHUNK):
        h = m.embed_tokens(mx.array([ids[start : start + CHUNK]]))
        att = create_attention_mask(h, cache[m.fa_idx])
        ssm = create_ssm_mask(h, cache[m.ssm_idx])
        for layer, c in zip(text.layers[:12], cache[:12], strict=True):
            h = layer(h, mask=ssm if layer.is_linear else att, cache=c)
        rows.append(mx.stop_gradient(h[0]))
    return rows


def project(text, hidden):
    return (
        text.model.embed_tokens.as_linear(hidden)
        if text.args.tie_word_embeddings
        else text.lm_head(hidden)
    )


def read_prefix(text, writer, bank, ids, cache=None):
    ids = mx.array([ids])
    suffix = text.model.embed_tokens(ids)
    prefix = writer.expand(writer.norm(bank))[None].astype(suffix.dtype)
    h = text.model(
        None, input_embeddings=mx.concatenate([prefix, suffix], axis=1), cache=cache
    )
    return h[:, SLOTS:]


def generate(text, tok, writer, bank, query_ids, cap=6):
    cache = text.make_cache()
    basis = isinstance(writer, CoefficientWriter)
    h = (
        writer.conditioned(text, bank, query_ids, cache)
        if basis
        else read_prefix(text, writer, bank, query_ids, cache)
    )
    lg = project(text, h)[:, -1]
    ids = []
    stop = "length"
    for step in range(cap):
        t = int(mx.argmax(lg))
        ids.append(t)
        if t == tok.eos_token_id or "\n" in tok.decode(ids):
            stop = "eos" if t == tok.eos_token_id else "newline"
            break
        if step + 1 < cap:
            lg = (
                project(text, writer.conditioned(text, bank, [t], cache))[:, -1]
                if basis
                else text(mx.array([[t]]), cache=cache)[:, -1]
            )
    raw = tok.decode(ids[:-1] if stop == "eos" else ids)
    return dict(ids=ids, text=raw, stop=stop, cache_bytes=sum(c.nbytes for c in cache))


def publish_bank(path, bank, weights_sha, *, basis=False):
    if bank.shape != ((16,) if basis else (SLOTS, WIDTH)) or bank.dtype != mx.bfloat16:
        raise ValueError("bank has incompatible type or shape")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        f = Path(tmp) / "bank.safetensors"
        mx.save_safetensors(
            str(f),
            {"bank": bank},
            metadata={
                "format": "p1-basis-1" if basis else "p1-bank-1",
                "weights": weights_sha,
            },
        )
        # Immutable publication. An existing revision can be reused after byte verification.
        try:
            os.link(f, path)
        except FileExistsError:
            if digest(path) != digest(f):
                raise ValueError(
                    "immutable bank path already contains a different edition"
                )
    return digest(path)


def restore_bank(path, weights_sha, *, basis=False):
    values, metadata = mx.load(str(path), format="safetensors", return_metadata=True)
    if metadata != {
        "format": "p1-basis-1" if basis else "p1-bank-1",
        "weights": weights_sha,
    } or set(values) != {"bank"}:
        raise ValueError("stale or incompatible bank")
    bank = values["bank"]
    if bank.shape != ((16,) if basis else (SLOTS, WIDTH)) or bank.dtype != mx.bfloat16:
        raise ValueError("invalid bank payload")
    return bank


def command(args):
    import time
    from .v3.features import Frozen

    start = time.perf_counter()
    frozen = Frozen(args.base)
    writer = EpisodicWriter(frozen.hidden_size)
    sha = digest(args.weights)
    writer.load_weights(str(args.weights))
    writer.eval()
    loaded = time.perf_counter()
    if args.operation == "write-bank":
        ids = frozen.tokenizer.encode(args.document.read_text())
        state = writer(middle_rows(frozen.text, ids))
        mx.eval(state)
        wrote = time.perf_counter()
        rev = publish_bank(args.bank, state, sha)
        return dict(
            sha256=rev,
            weights=sha,
            load_seconds=loaded - start,
            write_seconds=wrote - loaded,
            serialize_seconds=time.perf_counter() - wrote,
            raw_bytes=state.nbytes,
            serialized_bytes=args.bank.stat().st_size,
        )
    revision = digest(args.bank)
    if args.expected_sha and revision != args.expected_sha:
        raise ValueError("supplied revision differs from the bank content")
    state = restore_bank(args.bank, sha)
    mx.eval(state)
    restored = time.perf_counter()
    result = generate(
        frozen.text,
        frozen.tokenizer,
        writer,
        state,
        frozen.tokenizer.encode(args.question),
    )
    return dict(
        **result,
        load_seconds=loaded - start,
        restore_seconds=restored - loaded,
        query_seconds=time.perf_counter() - restored,
        source_open=False,
        revision=revision,
    )


class CoefficientWriter(nn.Module):
    """Generate 16 coefficients of a shared rank-one residual basis at the final hidden row."""

    def __init__(self, hidden_size):
        super().__init__()
        self.summary = nn.Linear(hidden_size, 128)
        self.recurrent = nn.Linear(128, 128, bias=False)
        self.coefficients = nn.Linear(128, 16)
        self.down = nn.Linear(hidden_size, 16, bias=False)
        self.up = nn.Linear(16, hidden_size, bias=False)

    def __call__(self, chunks):
        summary = mx.zeros((128,))
        for rows in chunks:
            summary = mx.tanh(self.summary(rows.mean(axis=0)) + self.recurrent(summary))
        return self.coefficients(summary).astype(mx.bfloat16)

    def conditioned(self, text, coefficients, ids, cache=None):
        h = text.model(mx.array([ids]), cache=cache)
        return h + self.up(self.down(h) * coefficients).astype(h.dtype)
