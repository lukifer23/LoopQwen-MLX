"""Fact accessibility probes on frozen Qwen banks. Inference on the frozen model only.

Taps (identical token ids, identical protocol):
  ``final``  post-final-norm states after all 24 blocks (the bank every earlier v3 arm read)
  ``mid``    the residual stream after block 12 (preselected, standardised, no norm)
Readouts (same projection width, head and optimiser budget everywhere):
  ``blind``    per-field learned query attends over the whole bank (no gold spans)
  ``aligned``  mean of the projected tokens inside the gold span (analyst control)
  ``literal``  token identity only (embedding of span tokens / bag of tokens), no Qwen state
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models import qwen3_5 as q35

LAYER = 12
WIDTH = 64
FIELDS = {"routing": ["node"], "ledger": [f"{k}{i}" for i in range(3) for k in ("stock", "price")]}
CLASSES = {"node": 16, "stock": 6, "price": 8}     # values: stock 0..5, price 0..7 (see build)


def field_type(name):
    return "node" if name == "node" else name.rstrip("0123456789")


def token_spans(frozen, rows):
    inner = frozen.tokenizer._tokenizer
    out = []
    for r in rows:
        enc = inner(r["prompt"], return_offsets_mapping=True, add_special_tokens=False)
        offs = enc["offset_mapping"]
        spans = {}
        for name, (a, b) in r["spans"].items():
            spans[name] = [i for i, (s, e) in enumerate(offs) if s < b and e > a]
            assert spans[name], (name, r["prompt"][a:b])
        out.append((enc["input_ids"], spans))
    return out


def taps(frozen, ids, layer=LAYER):
    """(mid, final) for a (B, L) id array. Padding is appended, so earlier rows are exact."""
    tm = frozen.text.model
    h = tm.embed_tokens(ids)
    fa = q35.create_attention_mask(h, None)
    ssm = q35.create_ssm_mask(h, None)
    mid = None
    for i, layer_ in enumerate(tm.layers):
        h = layer_(h, mask=ssm if layer_.is_linear else fa, cache=None)
        if i + 1 == layer:
            mid = h
    return mid, tm.norm(h)


def extract(frozen, rows, width=8):
    """Per-row (ids, spans, mid, final) as float16 numpy, plus a parity receipt."""
    meta = token_spans(frozen, rows)
    order = sorted(range(len(rows)), key=lambda i: len(meta[i][0]))
    out = [None] * len(rows)
    pad = frozen.tokenizer.eos_token_id
    parity = None
    for s in range(0, len(order), width):
        chunk = order[s : s + width]
        L = max(len(meta[i][0]) for i in chunk)
        ids = mx.array([meta[i][0] + [pad] * (L - len(meta[i][0])) for i in chunk], mx.int32)
        mid, fin = taps(frozen, ids)
        if parity is None:
            ref = frozen.model.hidden(ids[:1, : len(meta[chunk[0]][0])])
            n = len(meta[chunk[0]][0])
            parity = float(mx.max(mx.abs(ref[0].astype(mx.float32) - fin[0, :n].astype(mx.float32))))
        mx.eval(mid, fin)
        mid_np = np.array(mid.astype(mx.float16))
        fin_np = np.array(fin.astype(mx.float16))
        for k, i in enumerate(chunk):
            n = len(meta[i][0])
            out[i] = (meta[i][0], meta[i][1], mid_np[k, :n], fin_np[k, :n])
    return out, {"final_tap_parity_max_abs": parity, "layer": LAYER}


# ------------------------------------------------------------------ labels
def label_of(row, name):
    v = row["facts"][name]
    return ord(v) - 65 if name == "node" else int(v)


class Readout(nn.Module):
    """One small readout. ``mode`` in blind / aligned / literal-blind / literal-aligned."""

    def __init__(self, mode, in_dim, fields, vocab=0, width=WIDTH):
        super().__init__()
        self.mode, self.fields = mode, fields
        if mode.startswith("literal"):
            self.embed = nn.Embedding(vocab, width)
        else:
            self.proj = nn.Linear(in_dim, width, bias=False)
        self.queries = mx.random.normal((len(fields), width)) * 0.1
        self.head = {t: nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, CLASSES[t]))
                     for t in {field_type(f) for f in fields}}

    def encode(self, x, ids):
        return self.embed(ids) if self.mode.startswith("literal") else self.proj(x)

    def logits(self, x, ids, mask, span_masks):
        z = self.encode(x, ids)                                   # (B, L, W)
        out = {}
        for k, f in enumerate(self.fields):
            if self.mode.endswith("aligned"):
                m = span_masks[:, k].astype(mx.float32)
                pooled = (z * m[..., None]).sum(1) / mx.maximum(m.sum(1, keepdims=True), 1.0)
            else:
                s = (z @ self.queries[k]) * (WIDTH ** -0.5)
                s = mx.where(mask, s, -1e9)
                pooled = (mx.softmax(s, axis=-1)[..., None] * z).sum(1)
            out[f] = self.head[field_type(f)](pooled)
        return out


def pack(items, fields, tap):
    """Padded tensors for a list of extracted rows."""
    L = max(len(it[0]) for it in items)
    n, d = len(items), items[0][2].shape[1]
    x = np.zeros((n, L, d), np.float16)
    ids = np.zeros((n, L), np.int32)
    mask = np.zeros((n, L), bool)
    span = np.zeros((n, len(fields), L), bool)
    col = {"mid": 2, "final": 3}.get(tap, 3)
    for i, it in enumerate(items):
        k = len(it[0])
        x[i, :k] = it[col]
        ids[i, :k] = it[0]
        mask[i, :k] = True
        for j, f in enumerate(fields):
            span[i, j, it[1][f]] = True
    return x, ids, mask, span


def fit_readout(mode, tap, train, test, fields, family, seed=0, steps=500, batch=64,
                shuffle=False, stats=None, vocab=250000):
    """Train one readout under the fixed budget. Returns predictions on train and test.

    ``train``/``test`` hold ``rows`` and a prebuilt ``gpu`` tuple (x fp16, ids, mask, span);
    standardisation (training-token mean/std for the tap) is applied per batch on the GPU.
    """
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    X, ID, M, S = train["gpu"]
    Xe, IDe, Me, Se = test["gpu"]
    literal = mode.startswith("literal")
    if not literal:
        mu, sd = (mx.array(v) for v in stats)
        norm = lambda x: (x.astype(mx.float32) - mu) / sd
    else:
        norm = lambda x: x.astype(mx.float32)
    model = Readout(mode, X.shape[-1], fields, vocab if literal else 0)
    labels = {f: np.array([label_of(r, f) for r in train["rows"]]) for f in fields}
    if shuffle:
        perm = rng.permutation(len(train["rows"]))
        labels = {f: v[perm] for f, v in labels.items()}
    from mlx.optimizers import Adam

    opt = Adam(learning_rate=2e-3)

    def loss_fn(m, x, ids, mask, span, y):
        lg = m.logits(x, ids, mask, span)
        return sum(mx.mean(nn.losses.cross_entropy(lg[f], y[:, k])) for k, f in enumerate(fields)) / len(fields)

    vg = nn.value_and_grad(model, loss_fn)
    n = len(train["rows"])
    Y = mx.array(np.stack([labels[f] for f in fields], 1).astype(np.int32))
    for step in range(steps):
        idx = mx.array(rng.integers(0, n, size=batch))
        l, g = vg(model, norm(X[idx]), ID[idx], M[idx], S[idx], Y[idx])
        opt.update(model, g)
        mx.eval(model.parameters(), opt.state)

    def predict(x, ids, mask, span):
        out = {f: [] for f in fields}
        for s in range(0, len(x), 64):
            lg = model.logits(norm(x[s:s + 64]), ids[s:s + 64], mask[s:s + 64], span[s:s + 64])
            for f in fields:
                out[f].append(np.array(mx.argmax(lg[f], axis=-1)))
        return {f: np.concatenate(v) for f, v in out.items()}

    return predict(X, ID, M, S), predict(Xe, IDe, Me, Se)
