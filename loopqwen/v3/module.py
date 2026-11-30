"""The v3 recurrent state module.

Eight 128-wide slots sit between a frozen Qwen prefill and a frozen vocabulary
head. Nothing here touches the decoder: the backbone supplies a read-only evidence
bank and per-token hidden states, and the module supplies a residual correction
immediately before the language head.

Design commitments, all enforced in code and asserted by the qualifier:

* ``slots`` are the only mutable input carried between transition steps. The
  evidence bank is read-only for the whole episode.
* ``bridge`` has a zero-initialised output projection, so at initialisation the
  module is an exact bypass of Base and every module-on logit equals the frozen
  model's logit.
* ``module_off`` is a separate short-circuit rather than an accidental no-op.
* Transition counters and an intervention hook are explicit, so reset, swap and
  noise controls execute the same number of real updates as a normal episode.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

SLOTS = 8
WIDTH = 128
HIDDEN = 1024
NODE_CLASSES = 16
STOCK_CLASSES = 41      # 0..40
PRICE_CLASSES = 20      # $1..$20
ITEMS = 3
PARAMETER_CEILING = 3_000_000


class Counters:
    """Plain bookkeeping. Deliberately not a dict: MLX treats dict attributes on a
    module as submodules, and counters must never look like parameters."""

    __slots__ = ("transitions", "interventions", "episodes")

    def __init__(self):
        self.transitions = 0
        self.interventions = 0
        self.episodes = 0

    def as_dict(self):
        return {
            "transitions": self.transitions,
            "interventions": self.interventions,
            "episodes": self.episodes,
        }

    def reset(self):
        self.transitions = 0
        self.interventions = 0
        self.episodes = 0


class RecurrentState(nn.Module):
    def __init__(self, hidden=HIDDEN, slots=SLOTS, width=WIDTH, mid=192, inner=256):
        super().__init__()
        flat = slots * width
        self.slots = slots
        self.width = width
        self.flat = flat
        self.hidden_size = hidden
        self.mid = mid
        self.slot_embedding = mx.random.normal((slots, width)) * 0.02

        # Initial slots read the whole prompt once, pooled under the prompt mask.
        self.init_in = nn.Linear(hidden, inner, bias=False)
        self.init_out = nn.Linear(inner, flat, bias=False)

        # One learned transition, applied identically at every step.
        self.q = nn.Linear(flat, mid, bias=False)
        self.k = nn.Linear(hidden, mid, bias=False)
        self.v = nn.Linear(hidden, mid, bias=False)
        self.context = nn.Linear(mid, flat, bias=False)
        self.gate_in = nn.Linear(flat + flat, 128, bias=False)
        self.gate_out = nn.Linear(128, flat, bias=False)
        self.delta_in = nn.Linear(flat + flat, 128, bias=False)
        self.delta_out = nn.Linear(128, flat, bias=False)

        # Typed state readout. Training signal only; never used for serving.
        self.readout_in = nn.Linear(flat, inner, bias=False)
        self.read_node = nn.Linear(inner, NODE_CLASSES, bias=False)
        self.read_stock = nn.Linear(inner, ITEMS * STOCK_CLASSES, bias=False)
        self.read_price = nn.Linear(inner, ITEMS * PRICE_CLASSES, bias=False)
        self.read_total = nn.Linear(inner, 1, bias=False)

        # Residual bridge into the frozen head. Output starts at exactly zero.
        self.bridge_in = nn.Linear(hidden + flat, 128, bias=False)
        self.bridge_out = nn.Linear(128, hidden, bias=False)
        self.bridge_out.weight = mx.zeros_like(self.bridge_out.weight)

        self.module_off = False
        self.counters = Counters()

    # ------------------------------------------------------------------ state
    def initial(self, bank, mask):
        """Pool the read-only evidence once and shape the starting slots."""
        weight = mask.astype(mx.float32)
        total = mx.maximum(weight.sum(axis=-1, keepdims=True), 1.0)
        pooled = (bank.astype(mx.float32) * weight[..., None]).sum(axis=1) / total
        flat = self.init_out(nn.gelu(self.init_in(pooled)))
        shaped = flat.reshape(bank.shape[0], self.slots, self.width)
        return (shaped + self.slot_embedding).astype(mx.float32)

    def transition(self, slots, bank, mask):
        """One gated residual update. Returns the next slots and a progress vector."""
        batch = bank.shape[0]
        flat = slots.reshape(batch, self.flat)
        evidence = bank.astype(mx.float32)
        query = self.q(flat)[:, None, :]
        key = self.k(evidence)
        value = self.v(evidence)
        logits = (query * key).sum(axis=-1) * (self.mid ** -0.5)
        logits = mx.where(mask, logits, mx.array(-1e9, mx.float32))
        weight = mx.softmax(logits, axis=-1)
        pooled = (weight[..., None] * value).sum(axis=-2)
        context = self.context(pooled)
        fused = mx.concatenate([flat, context], axis=-1)
        gate = mx.sigmoid(self.gate_out(self.gate_in(fused)))
        delta = self.delta_out(mx.tanh(self.delta_in(fused)))
        update = gate * delta
        nxt = slots + update.reshape(batch, self.slots, self.width)
        progress = update.reshape(batch, self.slots, self.width)
        self.counters.transitions += 1
        return nxt.astype(mx.float32), progress

    def rollout(self, bank, mask, steps, *, mode="normal", hook=None, donor=None,
                donor_step=None, start=None):
        """Run ``steps`` real transitions.

        ``mode``:
          ``normal``  slots carry forward (the model under test)
          ``reset``   every step restarts from the initial slots but still runs the
                      same number of real updates
        ``start`` supplies carried slots (a resumed episode). When given, the episode
        begins from them instead of pooling the bank, and ``reset`` restarts from a
        fresh read of the *current* bank, i.e. the carried state is discarded.
        ``hook(step, slots, progress)`` is called after each update and may return
        replacement slots; it is how the swap and noise controls intervene.
        """
        fresh = self.initial(bank, mask)
        start = fresh if start is None else start
        if mode != "normal":
            start = fresh
        slots = start
        trail = [start]
        progress = []
        for step in range(steps):
            source = slots if mode == "normal" else start
            if donor is not None and donor_step == step:
                source = donor
                self.counters.interventions += 1
            nxt, delta = self.transition(source, bank, mask)
            slots = nxt
            progress.append(delta)
            if hook is not None:
                replaced = hook(step, slots, delta)
                if replaced is not None:
                    slots = replaced
                    self.counters.interventions += 1
            trail.append(slots)
        self.counters.episodes += 1
        return slots, trail, progress

    def reset_counters(self):
        self.counters.reset()
        return self.counters.as_dict()

    # ------------------------------------------------------------ serialisation
    @staticmethod
    def serialize(slots):
        """Compact learned state as bytes (float32, lossless)."""
        import numpy as np

        return np.array(slots.astype(mx.float32), dtype=np.float32, copy=True).tobytes()

    def deserialize(self, blob, batch=1):
        import numpy as np

        array = np.frombuffer(blob, dtype=np.float32).reshape(batch, self.slots, self.width)
        return mx.array(array.copy())

    # ---------------------------------------------------------------- readout
    def readout(self, slots):
        flat = slots.reshape(slots.shape[0], self.flat)
        hidden = nn.gelu(self.readout_in(flat))
        return {
            "node": self.read_node(hidden),
            "stock": self.read_stock(hidden).reshape(-1, ITEMS, STOCK_CLASSES),
            "price": self.read_price(hidden).reshape(-1, ITEMS, PRICE_CLASSES),
            "total": self.read_total(hidden)[:, 0],
        }

    # ----------------------------------------------------------------- bridge
    def residual(self, hidden, slots):
        """Residual correction to add before the frozen vocabulary head."""
        if self.module_off:
            return mx.zeros_like(hidden)
        batch, length, _ = hidden.shape
        flat = slots.reshape(batch, self.flat)
        flat = mx.broadcast_to(flat[:, None, :], (batch, length, self.flat))
        fused = mx.concatenate([hidden.astype(mx.float32), flat], axis=-1)
        return self.bridge_out(mx.tanh(self.bridge_in(fused)))

    def condition(self, hidden, slots):
        if self.module_off:
            return hidden
        return (hidden.astype(mx.float32) + self.residual(hidden, slots)).astype(
            hidden.dtype
        )


class SlotState(RecurrentState):
    """Pivot P1: entity-local slots with an explicit progress field.

    Each slot reads the evidence bank with its *own* query, both at initialisation and at
    every transition, so a slot can bind one entity (item, node, running total, progress)
    instead of sharing one pooled summary. The transition is still one shared set of
    weights applied identically at every step; slots exchange information only through a
    mean summary. Readout is slot-wise: slot 0 node, slots 0-2 stock/price, slot 3 total,
    slot 4 progress (steps completed). The bridge is unchanged and zero-initialised.
    """

    variant = "slot"

    def __init__(self, hidden=HIDDEN, slots=SLOTS, width=WIDTH, mid=192, inner=256):
        nn.Module.__init__(self)
        self.slots, self.width, self.flat = slots, width, slots * width
        self.hidden_size, self.mid = hidden, mid
        self.slot_embedding = mx.random.normal((slots, width)) * 0.02
        self.init_query = mx.random.normal((slots, mid)) * 0.02
        self.init_k = nn.Linear(hidden, mid, bias=False)
        self.init_v = nn.Linear(hidden, mid, bias=False)
        self.init_out = nn.Linear(mid, width, bias=False)
        self.q = nn.Linear(width, mid, bias=False)
        self.k = nn.Linear(hidden, mid, bias=False)
        self.v = nn.Linear(hidden, mid, bias=False)
        self.context = nn.Linear(mid, width, bias=False)
        self.mix = nn.Linear(width, width, bias=False)
        self.gate_in = nn.Linear(3 * width, 256, bias=False)
        self.gate_out = nn.Linear(256, width, bias=False)
        self.delta_in = nn.Linear(3 * width, 256, bias=False)
        self.delta_out = nn.Linear(256, width, bias=False)
        self.read_in = nn.Linear(width, inner, bias=False)
        self.read_node = nn.Linear(inner, NODE_CLASSES, bias=False)
        self.read_stock = nn.Linear(inner, STOCK_CLASSES, bias=False)
        self.read_price = nn.Linear(inner, PRICE_CLASSES, bias=False)
        self.read_total = nn.Linear(inner, 1, bias=False)
        self.read_progress = nn.Linear(inner, 8, bias=False)
        self.bridge_in = nn.Linear(hidden + self.flat, 128, bias=False)
        self.bridge_out = nn.Linear(128, hidden, bias=False)
        self.bridge_out.weight = mx.zeros_like(self.bridge_out.weight)
        self.module_off = False
        self.counters = Counters()

    def _attend(self, query, bank, mask, key, value):
        logits = (query @ key(bank.astype(mx.float32)).transpose(0, 2, 1)) * (self.mid ** -0.5)
        logits = mx.where(mask[:, None, :], logits, mx.array(-1e9, mx.float32))
        return mx.softmax(logits, axis=-1) @ value(bank.astype(mx.float32))

    def initial(self, bank, mask):
        query = mx.broadcast_to(self.init_query[None], (bank.shape[0], self.slots, self.mid))
        read = self._attend(query, bank, mask, self.init_k, self.init_v)
        return (self.init_out(read) + self.slot_embedding).astype(mx.float32)

    def transition(self, slots, bank, mask):
        read = self._attend(self.q(slots + self.slot_embedding), bank, mask, self.k, self.v)
        context = self.context(read)
        glob = mx.broadcast_to(self.mix(slots.mean(axis=1, keepdims=True)), slots.shape)
        fused = mx.concatenate([slots, context, glob], axis=-1)
        gate = mx.sigmoid(self.gate_out(self.gate_in(fused)))
        delta = self.delta_out(mx.tanh(self.delta_in(fused)))
        update = gate * delta
        self.counters.transitions += 1
        return (slots + update).astype(mx.float32), update

    def readout(self, slots):
        h = nn.gelu(self.read_in(slots))
        return {
            "node": self.read_node(h[:, 0]),
            "stock": self.read_stock(h[:, :ITEMS]),
            "price": self.read_price(h[:, :ITEMS]),
            "total": self.read_total(h[:, 3])[:, 0],
            "progress": self.read_progress(h[:, 4]),
        }


def size_of(tree):
    if isinstance(tree, dict):
        return sum(size_of(v) for v in tree.values())
    if isinstance(tree, (list, tuple)):
        return sum(size_of(v) for v in tree)
    return tree.size


def flatten_values(tree):
    if isinstance(tree, dict):
        for value in tree.values():
            yield from flatten_values(value)
    elif isinstance(tree, (list, tuple)):
        for value in tree:
            yield from flatten_values(value)
    else:
        yield tree


def build(seed=3101, variant="base"):
    mx.random.seed(seed)
    module = SlotState() if variant == "slot" else RecurrentState()
    module.eval()
    count = size_of(module.trainable_parameters())
    if count > PARAMETER_CEILING:
        raise RuntimeError(
            f"v3 module has {count} trainable parameters, over the "
            f"{PARAMETER_CEILING} ceiling"
        )
    return module, count


def frozen_positions(text_model):
    """Names of the frozen backbone tensors, for the immutability receipt."""
    from mlx.utils import tree_flatten

    return [name for name, _ in tree_flatten(text_model.parameters())]
