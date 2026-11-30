"""Clean-interface hidden-history executor (lineage m1). See registration A6.

The state is a fixed-size float vector (8 slots x 48). Typed starting facts and typed
operations go in; every later state is the model's own update. Supervised readouts (stock,
price, subtotal, total, an ordered pending-policy queue of six slots) exist for training and
scoring; none of them is fed back as state.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from loopqwen.v3 import clean, worlds

SLOTS, SLOT_DIM = 8, 48
D = SLOTS * SLOT_DIM
Q = 6
BINS = 1000
THERM = 31


def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, o))


def value_features(v):
    """Continuous value encoding: a percentage never seen in training stays representable."""
    v = v.astype(mx.float32)
    therm = (mx.arange(THERM, dtype=mx.float32)[None, :] < v[:, None]).astype(mx.float32)
    return mx.concatenate([therm, (v / 100.0)[:, None], (v / 25.0)[:, None]], -1)


class Executor(nn.Module):
    def __init__(self, noise_ln=True):
        super().__init__()
        self.noise_ln = noise_ln
        self.stock_emb = nn.Embedding(64, 32)
        self.price_emb = nn.Embedding(64, 32)
        self.init = _mlp(6 * 32, 512, D)
        self.kind_emb = nn.Embedding(8, 32)
        self.item_emb = nn.Embedding(4, 16)
        self.to_emb = nn.Embedding(4, 16)
        self.val_proj = nn.Linear(THERM + 2, 64)
        self.op_proj = nn.Linear(32 + 16 + 16 + 64, 256)
        self.norm = nn.LayerNorm(D)
        self.out_norm = nn.LayerNorm(D)
        self.upd = _mlp(D + 256, 768, D)
        self.gate = nn.Linear(D + 256, D)
        self.h_stock = nn.Linear(D, 3 * 41)
        self.h_price = nn.Linear(D, 3 * 21)
        self.h_sub = nn.Linear(D, BINS)
        self.h_total = nn.Linear(D, BINS)
        self.h_poltype = nn.Linear(D, Q * 3)
        self.h_polpct = nn.Linear(D, Q)

    def start(self, stock, price):
        x = mx.concatenate([self.stock_emb(stock).reshape(len(stock), -1),
                            self.price_emb(price).reshape(len(price), -1)], -1)
        return self.out_norm(self.init(x))

    def step(self, h, op):
        e = mx.concatenate([self.kind_emb(op["kind"]), self.item_emb(op["item"]), self.to_emb(op["to"]),
                            self.val_proj(value_features(op["value"]))], -1)
        f = mx.concatenate([self.norm(h), nn.gelu(self.op_proj(e))], -1)
        return self.out_norm(h + mx.sigmoid(self.gate(f)) * self.upd(f))

    def read(self, h):
        return {"stock": self.h_stock(h).reshape(-1, 3, 41), "price": self.h_price(h).reshape(-1, 3, 21),
                "sub": self.h_sub(h), "total": self.h_total(h),
                "poltype": self.h_poltype(h).reshape(-1, Q, 3), "polpct": self.h_polpct(h) * 25.0}


# ------------------------------------------------------------------- encoding
def encode(cases):
    """Typed arrays for same-length cases: starting facts, operations, per-step labels."""
    n, T = len(cases), len(cases[0]["instance"]["moves"])
    a = {"stock0": np.zeros((n, 3), np.int32), "price0": np.zeros((n, 3), np.int32),
         "kind": np.zeros((n, T), np.int32), "item": np.full((n, T), 3, np.int32), "to": np.full((n, T), 3, np.int32),
         "value": np.zeros((n, T), np.int32), "stock": np.zeros((n, T, 3), np.int32), "price": np.zeros((n, T, 3), np.int32),
         "sub": np.zeros((n, T), np.int32), "total": np.zeros((n, T), np.int32),
         "poltype": np.zeros((n, T, Q), np.int32), "polpct": np.zeros((n, T, Q), np.float32)}
    for i, c in enumerate(cases):
        inst = c["instance"]
        a["stock0"][i] = [x["stock"] for x in inst["items"]]
        a["price0"][i] = [x["price"] for x in inst["items"]]
        queue = []
        for t, m in enumerate(inst["moves"]):
            a["kind"][i, t] = clean.KINDS.index(m["kind"])
            a["item"][i, t] = m.get("item", 3)
            a["to"][i, t] = m.get("to", 3)
            a["value"][i, t] = int(m.get("value", 0))
            if m["kind"] in ("total_discount", "total_fee"):
                queue.append((1 if m["kind"] == "total_discount" else 2, int(m["value"])))
            s = c["states"][t]
            a["stock"][i, t], a["price"][i, t] = s["stock"], s["price"]
            a["sub"][i, t] = min(sum(x * y for x, y in zip(s["stock"], s["price"])), BINS - 1)
            a["total"][i, t] = min(int(s["total"]), BINS - 1)
            for q, (ty, pct) in enumerate(queue[:Q]):
                a["poltype"][i, t, q], a["polpct"][i, t, q] = ty, pct
    return a


def take(a, idx):
    return {k: v[idx] for k, v in a.items()}


def op_at(a, t):
    return {k: mx.array(a[k][:, t]) for k in ("kind", "item", "to", "value")}


def rollout(model, h, a, lo, hi, noise=0.0, reset_to=None):
    """Own-state steps lo..hi-1. ``reset_to`` restarts every step from that state (per-step reset)."""
    trail = []
    for t in range(lo, hi):
        src = reset_to if reset_to is not None else h
        if noise:
            src = src + noise * mx.sqrt(mx.mean(src ** 2, -1, keepdims=True)) * mx.random.normal(src.shape)
        h = model.step(src, op_at(a, t))
        trail.append(h)
    return h, trail


def loss_fn(model, a, noise=0.1):
    h = model.start(mx.array(a["stock0"]), mx.array(a["price0"]))
    _, trail = rollout(model, h, a, 0, a["kind"].shape[1], noise)
    total, terms = mx.array(0.0), 0
    for t, ht in enumerate(trail):
        r = model.read(ht)
        total = total + mx.mean(nn.losses.cross_entropy(r["stock"].reshape(-1, 41), mx.array(a["stock"][:, t]).reshape(-1)))
        total = total + mx.mean(nn.losses.cross_entropy(r["price"].reshape(-1, 21), mx.array(a["price"][:, t]).reshape(-1)))
        total = total + mx.mean(nn.losses.cross_entropy(r["sub"], mx.array(a["sub"][:, t])))
        total = total + 2.0 * mx.mean(nn.losses.cross_entropy(r["total"], mx.array(a["total"][:, t])))
        total = total + mx.mean(nn.losses.cross_entropy(r["poltype"].reshape(-1, 3), mx.array(a["poltype"][:, t]).reshape(-1)))
        present = (mx.array(a["poltype"][:, t]) > 0).astype(mx.float32)
        total = total + mx.sum(mx.abs(r["polpct"] - mx.array(a["polpct"][:, t])) * present) / (mx.sum(present) + 1.0) / 25.0
        terms += 6
    return total / terms


def decode(model, h):
    r = model.read(h)
    return {"stock": np.array(mx.argmax(r["stock"], -1)), "price": np.array(mx.argmax(r["price"], -1)),
            "sub": np.array(mx.argmax(r["sub"], -1)), "total": np.array(mx.argmax(r["total"], -1)),
            "poltype": np.array(mx.argmax(r["poltype"], -1)), "polpct": np.array(r["polpct"])}
