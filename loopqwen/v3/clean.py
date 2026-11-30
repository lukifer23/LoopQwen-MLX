"""Clean-interface execution arm (A4.3 / A4.4).

A typed verified starting state and typed ordered operations go in; one compact shared
transition updates the model's *own* state vector; typed readouts exist for supervision
and scoring only. The independent references create labels and score outputs. They never
apply a transition for the model. The state is 8 slots x 32 dims so slot interventions are
well defined.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np

SLOTS, SLOT_DIM = 8, 32
D = SLOTS * SLOT_DIM
KINDS = ("receive", "ship", "transfer", "reprice", "line_discount", "total_discount", "total_fee")
TOTAL_SCALE = 10.0


def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, o))


class Routing(nn.Module):
    family = "routing"

    def __init__(self, norm_out=False):
        super().__init__()
        self.norm_out = norm_out
        self.out_norm = nn.LayerNorm(D)
        self.node_emb = nn.Embedding(17, D)
        self.op_emb = nn.Embedding(4, D)
        self.init = _mlp(D, 256, D)
        self.key = _mlp(2 * D, 128, 64)
        self.query = _mlp(2 * D, 128, 64)
        self.val = nn.Linear(D, D)
        self.norm = nn.LayerNorm(D)
        self.upd = _mlp(3 * D, 512, D)
        self.gate = nn.Linear(3 * D, D)
        self.read = nn.Linear(D, 16)

    def start(self, b):
        return self.init(self.node_emb(b["start"]))

    def step(self, h, op, b):
        o = self.op_emb(op)
        k = self.key(mx.concatenate([self.node_emb(b["efrom"]), self.op_emb(b["eon"])], -1))
        q = self.query(mx.concatenate([h, o], -1))
        s = (q[:, None] * k).sum(-1) / 8.0
        s = mx.where(b["emask"], s, -1e9)
        pooled = (mx.softmax(s, -1)[..., None] * self.val(self.node_emb(b["eto"]))).sum(1)
        f = mx.concatenate([self.norm(h), o, pooled], -1)
        h = h + mx.sigmoid(self.gate(f)) * self.upd(f)
        return self.out_norm(h) if self.norm_out else h

    def readout(self, h):
        return {"node": self.read(h)}


class Ledger(nn.Module):
    family = "ledger"

    def __init__(self, norm_out=False, digits=False, total0=False):
        super().__init__()
        self.norm_out, self.digits, self.total0 = norm_out, digits, total0
        self.tot_emb = nn.Embedding(256, 32)
        self.out_norm = nn.LayerNorm(D)
        self.read_digits = nn.Linear(D, 30)
        self.stock_emb = nn.Embedding(64, 32)
        self.price_emb = nn.Embedding(64, 32)
        self.init = _mlp(6 * 32 + 32, 256, D)
        self.kind_emb = nn.Embedding(8, 64)
        self.item_emb = nn.Embedding(4, 32)
        self.to_emb = nn.Embedding(4, 32)
        self.val_emb = nn.Embedding(64, 64)
        self.op_proj = nn.Linear(64 + 32 + 32 + 64, 256)
        self.norm = nn.LayerNorm(D)
        self.upd = _mlp(D + 256, 512, D)
        self.gate = nn.Linear(D + 256, D)
        self.read = nn.Linear(D, 3 * 41 + 3 * 21 + 1)

    def start(self, b):
        t0 = mx.minimum(b["total0"], 255) if self.total0 else mx.zeros_like(b["total0"])
        x = mx.concatenate([self.stock_emb(b["stock0"]).reshape(len(b["stock0"]), -1),
                            self.price_emb(b["price0"]).reshape(len(b["price0"]), -1), self.tot_emb(t0)], -1)
        return self.init(x)

    def step(self, h, op, b):
        e = mx.concatenate([self.kind_emb(op["kind"]), self.item_emb(op["item"]),
                            self.to_emb(op["to"]), self.val_emb(op["value"])], -1)
        f = mx.concatenate([self.norm(h), nn.gelu(self.op_proj(e))], -1)
        h = h + mx.sigmoid(self.gate(f)) * self.upd(f)
        return self.out_norm(h) if self.norm_out else h

    def readout(self, h):
        r = self.read(h)
        out = {"stock": r[:, :123].reshape(-1, 3, 41), "price": r[:, 123:186].reshape(-1, 3, 21),
               "total": r[:, 186] * TOTAL_SCALE}
        if self.digits:
            d = self.read_digits(h).reshape(-1, 3, 10)
            out["digits"] = d
            out["total"] = (mx.argmax(d, -1) * mx.array([100, 10, 1])).sum(-1).astype(mx.float32)
        return out


# ------------------------------------------------------------------ tensors
def _ops(case, family):
    out = {"op": [], "kind": [], "item": [], "to": [], "value": []}
    for m in case["instance"]["moves"]:
        if family == "routing":
            out["op"].append(int(m))
        else:
            out["kind"].append(KINDS.index(m["kind"]))
            out["item"].append(m.get("item", 3))
            out["to"].append(m.get("to", 3))
            out["value"].append(int(m.get("value", 0)))
    return out


def tensorize(cases, lo=0, hi=None):
    """Batch of typed episodes (steps ``lo``..``hi``) and per-step gold fields."""
    family = cases[0]["family"]
    hi = hi if hi is not None else len(cases[0]["instance"]["moves"])
    n = len(cases)
    b, y = {}, {}
    if family == "routing":
        E = max(len(c["instance"]["edges"]) for c in cases)
        ef, eo, et = (np.zeros((n, E), np.int32) for _ in range(3))
        em = np.zeros((n, E), bool)
        for i, c in enumerate(cases):
            for j, e in enumerate(c["instance"]["edges"]):
                ef[i, j], eo[i, j], et[i, j], em[i, j] = e["from"], e["on"], e["to"], True
        b = {"efrom": mx.array(ef), "eon": mx.array(eo), "eto": mx.array(et), "emask": mx.array(em),
             "start": mx.array([c["instance"]["start"] for c in cases], mx.int32)}
        b["ops"] = [{"op": mx.array([c["instance"]["moves"][t] for c in cases], mx.int32)} for t in range(lo, hi)]
        y = {"node": np.array([[c["states"][t]["node"] for t in range(lo, hi)] for c in cases])}
        for i, c in enumerate(cases):
            pass
        b["ops"] = [o["op"] for o in b["ops"]]
        return b, y
    o = [_ops(c, "ledger") for c in cases]
    b["stock0"] = mx.array([[it["stock"] for it in c["instance"]["items"]] for c in cases], mx.int32)
    b["price0"] = mx.array([[it["price"] for it in c["instance"]["items"]] for c in cases], mx.int32)
    b["total0"] = mx.array([sum(it["stock"] * it["price"] for it in c["instance"]["items"]) for c in cases], mx.int32)
    b["ops"] = [{k: mx.array([o[i][k][t] for i in range(n)], mx.int32) for k in ("kind", "item", "to", "value")}
                for t in range(lo, hi)]
    y = {"stock": np.array([[c["states"][t]["stock"] for t in range(lo, hi)] for c in cases]),
         "price": np.array([[c["states"][t]["price"] for t in range(lo, hi)] for c in cases]),
         "total": np.array([[c["states"][t]["total"] for t in range(lo, hi)] for c in cases], np.float32)}
    return b, y


def start_state_fields(cases):
    """Typed fields of the starting state (host side, for the copy control and scoring)."""
    if cases[0]["family"] == "routing":
        return {"node": np.array([c["instance"]["start"] for c in cases])}
    stock = np.array([[i["stock"] for i in c["instance"]["items"]] for c in cases])
    price = np.array([[i["price"] for i in c["instance"]["items"]] for c in cases])
    return {"stock": stock, "price": price, "total": (stock * price).sum(1).astype(np.float32)}


def rollout(model, h0, b, steps=None, mode="normal", noise=0.0):
    """Own-state rollout. ``reset`` restarts from the typed start each step (same work).
    ``noise`` (training only) perturbs the model's own state before each step."""
    start = h0
    h, trail = h0, []
    for t, op in enumerate(b["ops"][:steps] if steps else b["ops"]):
        src = start if mode == "reset" else h
        if noise:
            src = src + noise * mx.sqrt(mx.mean(src ** 2, -1, keepdims=True)) * mx.random.normal(src.shape)
        h = model.step(src, op, b)
        trail.append(h)
    return h, trail


def loss_fn(model, b, y, noise=0.0):
    h = model.start(b)
    _, trail = rollout(model, h, b, noise=noise)
    total, terms = mx.array(0.0), 0
    for t, ht in enumerate(trail):
        r = model.readout(ht)
        if model.family == "routing":
            total = total + mx.mean(nn.losses.cross_entropy(r["node"], mx.array(y["node"][:, t])))
            terms += 1
        else:
            total = total + mx.mean(nn.losses.cross_entropy(r["stock"].reshape(-1, 41), mx.array(y["stock"][:, t]).reshape(-1)))
            total = total + mx.mean(nn.losses.cross_entropy(r["price"].reshape(-1, 21), mx.array(y["price"][:, t]).reshape(-1)))
            if "digits" in r:
                tot = mx.clip(mx.array(y["total"][:, t]).astype(mx.int32), 0, 999)
                dig = mx.stack([tot // 100, (tot // 10) % 10, tot % 10], -1)
                total = total + mx.mean(nn.losses.cross_entropy(r["digits"].reshape(-1, 10), dig.reshape(-1)))
            else:
                diff = (r["total"] - mx.array(y["total"][:, t])) / TOTAL_SCALE
                total = total + mx.mean(mx.where(mx.abs(diff) < 1, 0.5 * diff ** 2, mx.abs(diff) - 0.5))
            terms += 3
    return total / terms


def decode(model, h):
    r = model.readout(h)
    if model.family == "routing":
        return {"node": np.array(mx.argmax(r["node"], -1))}
    return {"stock": np.array(mx.argmax(r["stock"], -1)), "price": np.array(mx.argmax(r["price"], -1)),
            "total": np.array(r["total"])}


def full_state_ok(family, pred, gold, t=None):
    """Per-case complete-state correctness and per-field booleans at one step."""
    sel = (lambda a: a) if t is None else (lambda a: a[:, t])
    if family == "routing":
        ok = pred["node"] == sel(gold["node"])
        return ok, {"node": ok}
    s = (pred["stock"] == sel(gold["stock"])).all(-1) if pred["stock"].ndim == 2 else pred["stock"] == sel(gold["stock"])
    p = (pred["price"] == sel(gold["price"])).all(-1) if pred["price"].ndim == 2 else pred["price"] == sel(gold["price"])
    tt = np.rint(pred["total"]) == sel(gold["total"])
    return s & p & tt, {"stock": s, "price": p, "total_exact": tt}
