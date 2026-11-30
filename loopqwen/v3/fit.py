"""The v3 fit: frozen Qwen prefill, real recurrent rollout, endpoint through the head.

Loss composition for one batch:

* ``endpoint`` — cross entropy of the natural answer through the frozen vocabulary
  head, with the learned residual bridge applied to the frozen target states.
* ``fields`` — cross entropy / regression of the typed state readout at every
  transition step, supervised from verifier labels.
* ``preserve`` — an L2 penalty on the bridge residual over ordinary prompts, so the
  module has a direct incentive to stay out of the way when it has nothing to track.

The transition only ever consumes the module's own previous slots. Verifier labels
reach the readout heads and nothing else, so an inference episode cannot be given
gold state through the gradient path.
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from loopqwen.io import save
from loopqwen.v3 import module as v3module

FIELD_WEIGHT = 0.5
PRESERVE_WEIGHT = 0.02
TOTAL_SCALE = 100.0

PRESERVATION_PROMPTS = (
    "Name the capital of France.\nAnswer:\n",
    "Name the capital of Japan.\nAnswer:\n",
    "Name the capital of Australia.\nAnswer:\n",
    "What is the largest planet in the solar system?\nAnswer:\n",
    "Which gas do plants absorb from the air?\nAnswer:\n",
    "How many days are in a leap year?\nAnswer:\n",
    "Write a one sentence greeting for a new colleague.\nAnswer:\n",
    "Explain what a for loop does in one sentence.\nAnswer:\n",
    "What does HTTP stand for?\nAnswer:\n",
    "Name three primary colours.\nAnswer:\n",
    "What is the boiling point of water at sea level in Celsius?\nAnswer:\n",
    "Spell the word necessary.\nAnswer:\n",
)


class Batch:
    """One homogeneous training batch.

    ``lengths`` is shape (B,): each row's true supervised answer length. A carry batch
    also has a prefix bank (``pre_*``); its transitions split into ``pre_steps`` on the
    prefix and ``steps - pre_steps`` on the suffix, with the slots handed across.
    """

    __slots__ = ("keys", "rows", "evidence", "mask", "target", "labels", "lengths",
                 "family", "steps", "fields", "pre_evidence", "pre_mask", "pre_steps",
                 "initial_fields")

    def __init__(self, body, family, steps, fields, pre=None, pre_steps=0, initial_fields=False):
        self.initial_fields = initial_fields
        self.keys = body["keys"]
        self.rows = body["rows"]
        self.evidence = body["evidence"]
        self.mask = body["mask"]
        self.target = body["target"]
        self.labels = body["labels"]
        self.lengths = body["lengths"]
        self.family = family
        self.steps = steps
        self.fields = fields
        self.pre_evidence = pre["evidence"] if pre else None
        self.pre_mask = pre["mask"] if pre else None
        self.pre_steps = pre_steps

    def positions(self):
        total = sum(r["ev_len"] + r["tgt_len"] for r in self.rows)
        if self.pre_evidence is not None:
            total += int(self.pre_mask.sum().item())
        return int(total)

    def supervised_tokens(self):
        return int(self.lengths.sum())


def field_arrays(family, steps, rows):
    """Dense per-step targets. ``rows`` is batch-major: rows[batch][step]."""
    batch = len(rows)
    if family == "routing":
        return {
            "node": [
                [ord(rows[b][t]["node"]) - 65 for b in range(batch)]
                for t in range(steps)
            ]
        }
    return {
        "stock": [
            [[int(v) for v in rows[b][t]["stock"]] for b in range(batch)]
            for t in range(steps)
        ],
        "price": [
            [[int(v) - 1 for v in rows[b][t]["price"]] for b in range(batch)]
            for t in range(steps)
        ],
        "total": [
            [float(rows[b][t]["total"]) / TOTAL_SCALE for b in range(batch)]
            for t in range(steps)
        ],
    }


def initial_state(item):
    """Typed fields of the starting state, from the instance (host side, training only)."""
    inst = item["instance"]
    if item["family"] == "routing":
        return {"node": inst["nodes"][inst["start"]]}
    stock = [int(i["stock"]) for i in inst["items"]]
    price = [int(i["price"]) for i in inst["items"]]
    return {"stock": stock, "price": price,
            "total": sum(a * b for a, b in zip(stock, price))}


def masked_cross_entropy(logits, labels, lengths):
    """Mean token cross entropy over the true supervised tokens only.

    ``logits`` (B, T, V), ``labels`` (B, T), ``lengths`` (B,). Padding positions carry
    zero weight, whatever their logits are. Returns the mean over ``sum(lengths)``.
    """
    lengths = mx.array(lengths)
    if lengths.ndim != 1 or lengths.shape[0] != logits.shape[0]:
        raise ValueError(
            f"lengths must have shape ({logits.shape[0]},), got {tuple(lengths.shape)}"
        )
    valid = mx.arange(logits.shape[1])[None, :] < lengths[:, None]
    wide = logits.astype(mx.float32)
    selected = mx.take_along_axis(wide, labels[..., None], axis=-1)[..., 0]
    token = mx.logsumexp(wide, axis=-1) - selected
    weight = valid.astype(mx.float32)
    return (mx.where(valid, token, 0.0)).sum() / mx.maximum(weight.sum(), 1.0)


class Engine:
    """Owns the frozen backbone, the module and the optimizer."""

    def __init__(self, frozen, cache, seed=3101, learning_rate=3e-4,
                 weight_decay=0.01, out=None, variant="base", clip=None):
        self.frozen = frozen
        self.cache = cache
        self.variant = variant
        self.clip = clip
        self.module, self.parameters = v3module.build(seed, variant)
        self.optimizer = optim.AdamW(
            learning_rate=learning_rate, weight_decay=weight_decay,
            bias_correction=True,
        )
        self.step = 0
        self.positions = 0
        self.updated = 0
        self.out = Path(out) if out else None
        self.history = []
        self.preserve_bank = None
        self.preserve_mask = None
        self.preserve_hidden = None
        self._loss_and_grad = nn.value_and_grad(self.module, self._loss)

    # ------------------------------------------------------------------ loss
    def _episode(self, module, batch):
        """The slots after the real rollout, and the per-step trail."""
        if batch.pre_evidence is not None:
            carried, pre_trail, _ = module.rollout(
                batch.pre_evidence, batch.pre_mask, batch.pre_steps
            )
            slots, suf_trail, _ = module.rollout(
                batch.evidence, batch.mask, batch.steps - batch.pre_steps, start=carried
            )
            return slots, pre_trail + suf_trail[1:]
        slots, trail, _ = module.rollout(batch.evidence, batch.mask, batch.steps)
        return slots, trail

    def endpoint_logits(self, module, batch, slots):
        return self.frozen.model.project(module.condition(batch.target, slots))

    def _field_term(self, readout, family, targets, index):
        if family == "routing":
            return mx.mean(nn.losses.cross_entropy(readout["node"], mx.array(targets["node"][index]))), 1
        stock = mx.array(targets["stock"][index])
        price = mx.array(targets["price"][index])
        total = mx.array(targets["total"][index], mx.float32)
        loss = (
            mx.mean(nn.losses.cross_entropy(readout["stock"].reshape(-1, 41), stock.reshape(-1)))
            + mx.mean(nn.losses.cross_entropy(readout["price"].reshape(-1, 20), price.reshape(-1)))
            + mx.mean((readout["total"] - total) ** 2)
        )
        return loss, 3

    def _loss(self, module, batch):
        slots, trail = self._episode(module, batch)
        field_total = mx.array(0.0)
        field_terms = 0
        # batch.fields is indexed by state; with an initial-state target it has steps+1
        # entries (state 0 first), otherwise steps entries for states 1..steps.
        has_initial = batch.initial_fields
        for state in range(0 if has_initial else 1, batch.steps + 1):
            readout = module.readout(trail[state])
            index = state if has_initial else state - 1
            term, n = self._field_term(readout, batch.family, batch.fields, index)
            field_total = field_total + term
            field_terms += n
            if "progress" in readout:
                field_total = field_total + mx.mean(nn.losses.cross_entropy(
                    readout["progress"], mx.full((readout["progress"].shape[0],), state, dtype=mx.int32)))
                field_terms += 1
        field_total = field_total / max(1, field_terms)

        # ---- the natural answer, through the frozen head
        logits = self.endpoint_logits(module, batch, slots)
        endpoint = masked_cross_entropy(logits, batch.labels, batch.lengths)

        # ---- ordinary preservation pressure on the bridge
        preserve = mx.array(0.0)
        if self.preserve_bank is not None:
            slots_p, _, _ = module.rollout(
                self.preserve_bank, self.preserve_mask, batch.steps
            )
            residual = module.residual(self.preserve_hidden, slots_p)
            preserve = mx.mean(residual.astype(mx.float32) ** 2)

        total = endpoint + FIELD_WEIGHT * field_total + PRESERVE_WEIGHT * preserve
        return total, (endpoint, field_total, preserve)

    # ------------------------------------------------------------- training
    def prepare_preservation(self, width=64):
        prompt_ids = [
            self.frozen.tokenizer.encode(p) for p in PRESERVATION_PROMPTS
        ]
        hidden, lengths = self.frozen.forward_padded(prompt_ids)
        mx.eval(hidden)
        width = max(lengths)
        bank = hidden[:, :width]
        mask = mx.array(
            [[i < n for i in range(width)] for n in lengths]
        )
        self.preserve_bank = bank.astype(mx.float32)
        self.preserve_mask = mask
        self.preserve_hidden = bank.astype(mx.float32)
        return {"prompts": len(prompt_ids), "width": width}

    def train_step(self, batch):
        (loss, parts), grads = self._loss_and_grad(self.module, batch)
        if self.clip:
            grads, _ = optim.clip_grad_norm(grads, self.clip)
        self.optimizer.update(self.module, grads)
        mx.eval(loss, self.module.parameters(), self.optimizer.state)
        self.step += 1
        self.updated += 1
        self.positions += batch.positions()
        return float(loss), [float(p) for p in parts]

    # ------------------------------------------------------------- reporting
    def evaluate_loss(self, batches):
        rows = []
        for batch in batches:
            (loss, parts) = self._loss(self.module, batch)
            mx.eval(loss, parts)
            rows.append((float(loss), [float(p) for p in parts]))
        return rows

    # ------------------------------------------------------------- checkpoint
    def save(self, root, extra=None):
        from loopqwen.checkpoint import write

        Path(root).mkdir(parents=True, exist_ok=True)
        state = {
            "module": "loopqwen-v3",
            "step": self.step,
            "positions": self.positions,
            "updates": self.updated,
            "parameters": self.parameters,
            "optimizer": "AdamW",
            "variant": self.variant,
            "history": self.history[-200:],
            **(extra or {}),
        }
        write(root, self.module, self.optimizer, state)
        return state

    def restore(self, root):
        from loopqwen.checkpoint import restore

        state = restore(root, self.module, self.optimizer)
        self.step = state["step"]
        self.positions = state["positions"]
        self.updated = state.get("updates", state["step"])
        self.history = state.get("history", [])
        return state


def grad_probe(engine, batch):
    """Diagnostics for the M0 gate: where the gradient actually flows."""
    (loss, parts), grads = engine._loss_and_grad(engine.module, batch)
    mx.eval(loss, grads)
    leaves = {}

    def walk(tree, prefix=""):
        if isinstance(tree, dict):
            for key, value in tree.items():
                walk(value, f"{prefix}.{key}" if prefix else key)
        elif isinstance(tree, (list, tuple)):
            for i, value in enumerate(tree):
                walk(value, f"{prefix}[{i}]")
        else:
            leaves[prefix] = tree

    walk(grads)
    finite = all(bool(mx.all(mx.isfinite(v)).item()) for v in leaves.values())
    norm = float(mx.sqrt(sum(float(mx.sum(v.astype(mx.float32) ** 2)) for v in leaves.values())))
    return {
        "loss": float(loss),
        "parts": [float(p) for p in parts],
        "grad_tensors": len(leaves),
        "grad_finite": finite,
        "grad_norm": norm,
        "grad_abs": {
            name: float(mx.max(mx.abs(v.astype(mx.float32))))
            for name, v in leaves.items()
        },
    }


def isolated_grad_probe(engine, batch, keys):
    """Gradient magnitude that reaches specific parameter groups."""
    (loss, parts), grads = engine._loss_and_grad(engine.module, batch)
    mx.eval(loss, grads)

    def dig(tree, path):
        node = tree
        for part in path.split("."):
            node = node[part]
        return node

    def leaves(tree):
        if isinstance(tree, dict):
            for value in tree.values():
                yield from leaves(value)
        elif isinstance(tree, (list, tuple)):
            for value in tree:
                yield from leaves(value)
        else:
            yield tree

    out = {}
    for label, path in keys.items():
        values = list(leaves(dig(grads, path)))
        out[label] = float(
            mx.max(mx.stack([mx.max(mx.abs(v.astype(mx.float32))) for v in values]))
        ) if values else 0.0
    return out


def parameter_delta(before, after):
    """Largest and mean absolute change in the new module's tensors."""
    largest = 0.0
    changed = 0
    for key, value in before.items():
        other = after[key]
        diff = float(mx.max(mx.abs(value - other)))
        if diff > 0:
            changed += 1
        largest = max(largest, diff)
    return {"max_abs_delta": largest, "tensors_changed": changed,
            "tensors": len(before)}


def snapshot(module):
    from mlx.utils import tree_flatten

    return {k: mx.array(v) for k, v in tree_flatten(module.trainable_parameters())}


def now():
    return time.monotonic()


class Curriculum:
    """Deterministic bucket sampler over the cached feature rows.

    Batches are homogeneous in (family, transitions, prefix transitions) so the typed
    readout and the endpoint share one target layout. Full episodes appear twice per
    cycle for every split episode, so about a third of batches are interrupted
    episodes. The cursor fully identifies which batch is next: a resume replays the
    identical order.
    """

    CARRY_EVERY = 2

    def __init__(self, cache, items, seed=3101, batch_size=4, initial_fields=False):
        self.initial_fields = initial_fields
        self.cache = cache
        self.items = items
        self.seed = seed
        self.batch_size = batch_size
        self.buckets = {}
        for row in cache.rows:
            if row.get("kind") == "prefix":
                continue
            key = (row["family"], row["steps"], row.get("pre_steps", 0))
            self.buckets.setdefault(key, []).append(row["key"])
        for key in self.buckets:
            self.buckets[key].sort()
        full = sorted(k for k in self.buckets if k[2] == 0)
        carry = sorted(k for k in self.buckets if k[2] > 0)
        order = []
        for _ in range(self.CARRY_EVERY):
            order.extend(full)
        order.extend(carry)
        self.order = order
        self.cursor = 0

    def describe(self):
        return {
            "buckets": {
                f"{f}/K{t}" + (f"/pre{j}" if j else ""): len(v)
                for (f, t, j), v in sorted(self.buckets.items())
            },
            "cycle": len(self.order),
            "batch_size": self.batch_size,
            "seed": self.seed,
        }

    def at(self, cursor):
        bucket = self.order[cursor % len(self.order)]
        family, steps, pre_steps = bucket
        keys = self.buckets[bucket]
        rng = random.Random(f"{self.seed}:{cursor}")
        chosen = rng.sample(keys, min(self.batch_size, len(keys)))
        body = self.cache.batch(chosen)
        pre = None
        if pre_steps:
            pre = self.cache.batch([self.cache.by_key[k]["pre"] for k in chosen])
        rows = []
        for key in chosen:
            item = self.items[self.cache.by_key[key]["row"]]
            states = item["fields"][:steps]
            if self.initial_fields:
                states = [initial_state(item)] + states
            rows.append(states)
        count = steps + (1 if self.initial_fields else 0)
        return Batch(body, family, steps, field_arrays(family, count, rows), pre, pre_steps,
                     self.initial_fields)

    def next(self):
        batch = self.at(self.cursor)
        self.cursor += 1
        return batch
