"""Qwen3.5-0.8B's native state: cache snapshot, restore and patching (lineage n1).

Everything here runs the *unmodified* frozen text model through its ordinary cache API.
GDN layers carry a fixed-size state (conv state, recurrent state); full-attention layers carry
K and V. A snapshot copies exactly those arrays, so a resumed episode receives only the
serialised state plus new tokens.
"""

from __future__ import annotations

import re

import mlx.core as mx
from mlx_lm.models import qwen3_5 as q35
from mlx_lm.models.cache import ArraysCache, KVCache

from loopqwen.v3 import render, worlds


class Native:
    def __init__(self, frozen):
        self.f = frozen
        self.text = frozen.text
        self.tok = frozen.tokenizer
        linear = [bool(l.is_linear) for l in self.text.model.layers]
        self.gdn = [i for i, v in enumerate(linear) if v]
        self.attn = [i for i, v in enumerate(linear) if not v]
        self.eos = {frozen.tokenizer.eos_token_id}
        for t in ("\n", "\n\n"):
            ids = self.tok.encode(t)
            if len(ids) == 1:
                self.eos.add(ids[0])
        self.eos_blank = {frozen.tokenizer.eos_token_id}
        ids = self.tok.encode("\n\n")
        if len(ids) == 1:
            self.eos_blank.add(ids[0])

    def ids(self, text):
        return self.tok.encode(text)

    # ----------------------------------------------------------------- cache
    def new_cache(self):
        return self.text.make_cache()

    def feed(self, ids, cache):
        logits = self.text(mx.array([list(ids)], mx.int32), cache=cache)[:, -1]
        mx.eval(logits)
        return logits

    def snapshot(self, cache):
        """Serialise: per layer ('gdn', [conv, ssm]) or ('kv', K, V) as independent arrays."""
        snap = []
        for c in cache:
            if isinstance(c, ArraysCache):
                snap.append(("gdn", [mx.array(a) for a in c.cache]))
            else:
                snap.append(("kv", mx.array(c.keys[..., : c.offset, :]), mx.array(c.values[..., : c.offset, :])))
        mx.eval([a for s in snap for a in (s[1] if s[0] == "gdn" else s[1:])])
        return snap

    def restore(self, snap):
        cache = self.new_cache()
        for c, s in zip(cache, snap):
            if s[0] == "gdn":
                c.cache = [mx.array(a) for a in s[1]]
            else:
                c.keys, c.values = mx.array(s[1]), mx.array(s[2])
                c.offset = s[1].shape[2]
        return cache

    def mix(self, gdn_from, kv_from, gdn_layers=None):
        """Cache with GDN states taken from ``gdn_from`` (all layers, or only ``gdn_layers``) and the
        rest, including all KV, from ``kv_from``."""
        out = []
        for i, (a, b) in enumerate(zip(gdn_from, kv_from)):
            if a[0] == "gdn":
                use = a if (gdn_layers is None or i in gdn_layers) else b
                out.append(use)
            else:
                out.append(b)
        return out

    @staticmethod
    def displacement(a, b):
        sq = 0.0
        for x, y in zip(a, b):
            if x[0] == "gdn":
                for u, v in zip(x[1], y[1]):
                    sq += float(mx.sum((u.astype(mx.float32) - v.astype(mx.float32)) ** 2))
        return sq ** 0.5

    def noised(self, own, donor, seed):
        """Own GDN state plus the donor displacement with its entries shuffled within each tensor:
        same size and value distribution as the real swap, structure destroyed."""
        import numpy as np

        rng = np.random.default_rng(seed)
        out = []
        for o, d in zip(own, donor):
            if o[0] == "gdn":
                new = []
                for a, b in zip(o[1], d[1]):
                    diff = np.array((b.astype(mx.float32) - a.astype(mx.float32)).reshape(-1))
                    z = rng.permutation(diff).reshape(a.shape)
                    new.append((a.astype(mx.float32) + mx.array(z)).astype(a.dtype))
                out.append(("gdn", new))
            else:
                out.append(o)
        return out

    # ------------------------------------------------------------- generation
    def generate(self, cache, logits, max_tokens=10, stops=None):
        stops = self.eos if stops is None else stops
        out = []
        for _ in range(max_tokens):
            t = int(mx.argmax(logits[0]))
            if t in stops:
                break
            out.append(t)
            logits = self.feed([t], cache)
        return self.tok.decode(out)

    def forward_taps(self, ids, cache):
        """Residual stream after each block at every fed position, through the real cache path."""
        tm = self.text.model
        h = tm.embed_tokens(mx.array([list(ids)], mx.int32))
        fa_idx, ssm_idx = tm.fa_idx, tm.ssm_idx
        fa = q35.create_attention_mask(h, cache[fa_idx])
        ssm = q35.create_ssm_mask(h, cache[ssm_idx])
        taps = []
        for layer, c in zip(tm.layers, cache):
            h = layer(h, mask=ssm if layer.is_linear else fa, cache=c)
            taps.append(h)
        taps.append(tm.norm(h))
        return taps


# ----------------------------------------------------------------- text tasks
FINAL = re.compile(r"FINAL:\s*([A-P])\b")


def parse(text):
    m = FINAL.search(text)
    return m.group(1) if m else None


def trace_of(case):
    inst = case["instance"]
    labels = [inst["nodes"][inst["start"]]] + [s["label"] for s in case["states"]]
    return " -> ".join(labels)


def single_prompt(case):
    return render.routing(case["instance"], "work_order")


def episode_text(case, j, rep=True):
    return carry_prefix(case, j) + "\n" + carry_suffix(case, j, rep)


def carry_prefix(case, j):
    return render.carry_prefix(case["instance"], j)


def carry_suffix(case, j, rep=True):
    inst = case["instance"]
    if rep:
        return render.carry_suffix(inst, j)
    moves = ", then ".join(worlds.CONDITION_WORDS[m] for m in inst["moves"][j:])
    return ("Next shift. The part is wherever the last shift left it. Follow "
            f"{len(inst['moves']) - j} more move{'s' if len(inst['moves']) - j > 1 else ''}, in this order: {moves}.\n\n"
            "Report the station the part finishes at. Write the last line as:\nFINAL: <station label>\n\nAnswer:\n")


def exemplar_block(cases, mode, js=None):
    """Few-shot preamble. mode: 'answer' | 'trace' (single prompts) | 'carry-rep' | 'carry-norep'."""
    parts = []
    for i, c in enumerate(cases):
        gold = c["endpoint"]["label"]
        if mode == "answer":
            parts.append(single_prompt(c) + f"FINAL: {gold}\n\n")
        elif mode == "trace":
            parts.append(single_prompt(c) + f"Trace: {trace_of(c)}\nFINAL: {gold}\n\n")
        else:
            j = (js[i] if js else 1)
            parts.append(episode_text(c, j, mode == "carry-rep") + f"FINAL: {gold}\n\n")
    return "".join(parts)


# ----------------------------------------------------------------- recall task
def recall_world(rng, n, digits=4):
    ids = rng.sample(range(1, 90), n)
    return [{"name": f"Unit {i:02d}", "code": f"{rng.randrange(10 ** (digits - 1), 10 ** digits)}"} for i in ids]


def recall_prefix(world):
    return "Night shift locker codes.\n" + "\n".join(f"{u['name']}: {u['code']}" for u in world) + "\n\n"


def recall_suffix(name):
    return f"Day shift question: what is the code for {name}?\nAnswer:"


PAD = "End of the list. No other codes are posted tonight.\n"


def recall_prefix_pad(world):
    """Prefix with a filler line after the facts so no fact sits in the 3-token convolution window."""
    return recall_prefix(world).rstrip("\n") + "\n" + PAD + "\n"
