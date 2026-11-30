"""LoopQwen v2.1: 4-layer prelude, weight-tied 12-layer recurrent body, 8-layer coda.

The historical ``LoopedModel`` and its v1/v2 exports are untouched. This module is a
new decoder used only by the v2.1 lineage.

* Pass 0 executes the ordinary path, so K1 equals Base at initialization.
* Passes 1..K-1 re-enter with ``h + sigmoid(a) * (A - h)`` where ``A`` is the frozen
  prelude state of the same token position.
* Optional per-position registers implement the memory experiment. They are disabled
  on the mechanism path and on K1.
* A small state readout is training-only and never exported for serving.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.tuner.lora import LoRALinear

from .io import digest, read
from .looped_model import LoopedModel
from .recurrence import Span
from .recurrent_cache import SiteCache

PRELUDE = 4
BODY_START = 4
BODY_END = 16
CODA_START = 16
REGISTER_SLOTS = 4
REGISTER_WIDTH = 64
READOUT_FIELDS = (("node", 32), ("stock0", 64), ("stock1", 64), ("stock2", 64),
                  ("total", 64), ("power0", 64), ("power1", 64), ("power2", 64),
                  ("power3", 64))
READOUT_WIDTH = sum(width for _, width in READOUT_FIELDS)


class RegisterMemory(nn.Module):
    """Four 64-wide per-position registers with shared gated read and write.

    Parameter count with the default widths is 946,176, under the registered 1M
    ceiling. The read output projection starts at zero, so K1 is unaffected and
    later passes begin from the ordinary path.
    """

    def __init__(self, width=1024, slots=REGISTER_SLOTS, rank=REGISTER_WIDTH, hidden=128):
        super().__init__()
        flat = slots * rank
        self.slots = slots
        self.rank = rank
        self.slot_embedding = mx.random.normal((slots, rank)) * 0.02
        self.initial = nn.Linear(width, flat, bias=False)
        self.mix_in = nn.Linear(flat, hidden, bias=False)
        self.mix_out = nn.Linear(hidden, flat, bias=False)
        self.read_gate = nn.Linear(flat, flat, bias=False)
        self.read_value = nn.Linear(flat, width, bias=False)
        self.read_value.weight = mx.zeros_like(self.read_value.weight)
        self.write_gate = nn.Linear(width + flat, flat, bias=False)
        self.write_value = nn.Linear(width + flat, flat, bias=False)

    def initial_state(self, h):
        base = self.initial(h)
        return (base[:, :, None, :] + self.slot_embedding).astype(h.dtype)

    def _mix(self, flat):
        return flat + self.mix_out(nn.gelu(self.mix_in(flat)))

    def read(self, registers, h):
        flat = registers.reshape(*registers.shape[:-2], -1)
        mixed = self._mix(flat)
        value = self.read_value(mixed)
        gate = mx.sigmoid(self.read_gate(mixed))
        return (value * gate).astype(h.dtype)

    def write(self, registers, h):
        flat = registers.reshape(*registers.shape[:-2], -1)
        joined = mx.concatenate([h, flat], axis=-1)
        proposal = self._mix(self.write_value(joined))
        gate = mx.sigmoid(self.write_gate(joined))
        updated = flat + gate * proposal
        return updated.reshape(*registers.shape[:-2], self.slots, self.rank).astype(h.dtype)


class StateReadout(nn.Module):
    """Training-only shared linear readout over typed state fields."""

    def __init__(self, width=1024):
        super().__init__()
        self.projection = nn.Linear(width, READOUT_WIDTH, bias=True)

    def __call__(self, h):
        return self.projection(h)


class V21Cache(SiteCache):
    """Per-(layer, pass) histories with an explicit weights/depth/layout/prefix identity."""

    def __init__(self, model, max_kv_size=None, *, left_padding=None):
        super().__init__(model, max_kv_size, left_padding=left_padding)
        self.dtype = str(model.text.model.embed_tokens.weight.dtype)
        self.registers = model.registers is not None
        self.prefix = None

    def bind_prefix(self, ids):
        self.prefix = hashlib.sha256(
            b"v21-prefix:" + bytes(str(tuple(int(i) for i in ids)), "utf8")
        ).hexdigest()
        return self.prefix

    def validate(self, model, window_size):
        super().validate(model, window_size)
        if str(model.text.model.embed_tokens.weight.dtype) != self.dtype:
            raise ValueError("Cache dtype differs from its model")
        if (model.registers is not None) != self.registers:
            raise ValueError("Cache register topology differs from its model")

    def validate_prefix(self, ids):
        expected = hashlib.sha256(
            b"v21-prefix:" + bytes(str(tuple(int(i) for i in ids)), "utf8")
        ).hexdigest()
        if self.prefix is not None and self.prefix != expected:
            raise ValueError("Cache was built for a different token prefix")
        return expected


class V21Model(LoopedModel):
    """Subclass so cache and export helpers share the historical interface."""

    def __init__(self, text, span=None, *, registers=False, alpha=0.2, readout=True):
        nn.Module.__init__(self)
        self._generation = object()
        self.text = text
        self.span = span or Span(BODY_START, BODY_END - BODY_START, 3, "input_anchor")
        if self.span.start != BODY_START or self.span.start + self.span.length != BODY_END:
            raise ValueError("v2.1 requires the registered 4-12-8 split")
        self.span.sites(len(text.layers))
        self.checkpointing = False
        self.alpha_override = None
        if not 0 < alpha < 1:
            raise ValueError("Initial interpolation must be strictly between 0 and 1")
        self.alpha_logit = mx.array(math.log(alpha / (1 - alpha)))
        self.registers = RegisterMemory() if registers else None
        self.state_readout = StateReadout() if readout else None

    @property
    def args(self):
        return self.text.args

    def make_cache(self, max_kv_size=None, *, left_padding=None):
        return V21Cache(self, max_kv_size, left_padding=left_padding)

    def _run(self, h, indices, cache=None, physical=0, window_size=None):
        for i in indices:
            layer = self.text.layers[i]
            state = None if cache is None else cache.slots[i, physical]
            mask = (
                create_ssm_mask(h, state)
                if layer.is_linear
                else create_attention_mask(h, state, window_size=window_size)
            )
            if self.training and self.checkpointing and BODY_START <= i < BODY_END:
                h = nn.utils.checkpoint(layer, lambda x, l=layer, m=mask: l(x, mask=m))(h)
            else:
                h = layer(h, mask=mask, cache=state)
        return h

    def prelude(self, h, cache=None, window_size=None):
        return self._run(h, range(PRELUDE), cache, 0, window_size)

    def coda(self, h, cache=None, window_size=None):
        return self.text.model.norm(
            self._run(h, range(CODA_START, len(self.text.layers)), cache, 0, window_size)
        )

    def prefix_hidden(self, ids):
        return self.prelude(self.text.model.embed_tokens(ids))

    def _pass(self, h, anchor, registers, physical, cache, window_size):
        if physical:
            h = (h + self.effective_alpha() * (anchor - h)).astype(h.dtype)
            if registers is not None:
                h = (h + self.registers.read(registers, h)).astype(h.dtype)
        h = self._run(h, range(BODY_START, BODY_END), cache, physical, window_size)
        if registers is not None and physical:
            registers = self.registers.write(registers, h)
        return h, registers

    def hidden(self, ids, cache=None, window_size=None, observer=None, patch=None):
        if cache is not None:
            cache.validate(self, window_size)
        h = self.text.model.embed_tokens(ids)
        anchor = self.prelude(h, cache, window_size)
        h = anchor
        if patch is not None:
            h = patch(h, -1)
        registers = self.registers.initial_state(anchor) if self.registers else None
        for physical in range(self.span.passes):
            h, registers = self._pass(
                h, anchor, registers, physical, cache, window_size
            )
            if patch is not None:
                h = patch(h, physical)
            if observer is not None:
                observer("exit", physical, h)
        return self.coda(h, cache, window_size)

    def pass_states(self, ids, passes, observer=None, patch=None):
        """Uncached training exits. No target token or gold state enters the graph."""
        h = self.text.model.embed_tokens(ids)
        anchor = self.prelude(h)
        h = anchor
        if patch is not None:
            h = patch(h, -1)
        registers = self.registers.initial_state(anchor) if self.registers else None
        states = []
        for physical in range(passes):
            h, registers = self._pass(h, anchor, registers, physical, None, None)
            if patch is not None:
                h = patch(h, physical)
            if observer is not None:
                observer("exit", physical, h)
            states.append(h)
        return anchor, states

    def __call__(self, ids, cache=None, patch=None):
        return self.project(self.hidden(ids, cache, patch=patch))


def locate(layer, name):
    if name == "attention":
        return layer.linear_attn if layer.is_linear else layer.self_attn
    raise ValueError(name)


def install(text, *, passes=3, seed=2141, registers=False, readout=True, alpha=0.2):
    """Freeze the prelude, coda and head; attach shared body adapters and readout."""
    text.freeze()
    model = V21Model(
        text,
        Span(BODY_START, BODY_END - BODY_START, passes, "input_anchor"),
        registers=registers,
        alpha=alpha,
        readout=readout,
    )
    mx.random.seed(seed)
    for index in range(BODY_START, BODY_END):
        layer = text.layers[index]
        attention = layer.linear_attn if layer.is_linear else layer.self_attn
        name = "out_proj" if layer.is_linear else "o_proj"
        projection = getattr(attention, name)
        adapter = LoRALinear.from_base(projection, r=16, scale=2, dropout=0)
        adapter.linear.freeze()
        setattr(attention, name, adapter)
        for target in ("up_proj", "down_proj"):
            projection = getattr(layer.mlp, target)
            adapter = LoRALinear.from_base(projection, r=16, scale=2, dropout=0)
            adapter.linear.freeze()
            setattr(layer.mlp, target, adapter)
    model.trainable_names = [name for name, _ in tree_flatten(model.trainable_parameters())]
    model.eval()
    return model


def supervised_names(model):
    return [name for name, _ in tree_flatten(model.trainable_parameters())]


def audit_trainables(model, receipt_path=None):
    """Prove which tensors can receive gradients and that the backbone is frozen."""
    trainable = [name for name, _ in tree_flatten(model.trainable_parameters())]
    all_parameters = {name for name, _ in tree_flatten(model.parameters())}
    forbidden = [
        name
        for name in trainable
        if name.startswith(("text.model.layers.0.", "text.model.layers.1.",
                            "text.model.layers.2.", "text.model.layers.3.",
                            "text.model.norm", "text.model.embed_tokens"))
        or any(
            name.startswith(f"text.model.layers.{index}.")
            for index in range(CODA_START, len(model.text.layers))
        )
    ]
    body_adapters = [
        name
        for name in trainable
        if name.startswith("text.model.layers.")
        and BODY_START <= int(name.split(".")[3]) < BODY_END
        and name.endswith(("lora_a", "lora_b"))
    ]
    count = sum(value.size for _, value in tree_flatten(model.trainable_parameters()))
    receipt = {
        "trainable_tensors": len(trainable),
        "trainable_parameters": count,
        "body_adapter_tensors": len(body_adapters),
        "frozen_violations": forbidden,
        "frozen_parameter_count": len(all_parameters - set(trainable)),
        "names": trainable,
    }
    if receipt_path is not None:
        from .io import save

        save(receipt_path, receipt)
    return receipt


def load_v21(directory, spec, *, readout=False):
    """Build the architecture from a policy directory and load its fitted tensors."""
    directory = Path(directory)
    path = directory / "v21.safetensors"
    if digest(path) != spec["weights"]:
        raise ValueError("v2.1 weights differ from their registration")
    from .middle_depth import donor

    text, tokenizer = donor(directory, "base")
    model = install(
        text,
        passes=spec["passes"],
        seed=spec.get("seed", 2141),
        registers=spec.get("registers", False),
        readout=readout,
        alpha=spec.get("alpha_init", 0.2),
    )
    weights = mx.load(str(path))
    weights = {
        name: value
        for name, value in weights.items()
        if not name.startswith("state_readout.")
    }
    expected = dict(tree_flatten(model.trainable_parameters()))
    if weights.keys() != expected.keys() or any(
        value.shape != expected[key].shape or value.dtype != expected[key].dtype
        for key, value in weights.items()
    ):
        raise ValueError("v2.1 tensor inventory differs from the architecture")
    model.load_weights(list(weights.items()), strict=False)
    model.eval()
    return model, tokenizer


def load_bundle(directory, spec):
    """Serving entry point used by the standalone CLI for export schema 5."""
    from .tool_cli import open_assistant  # noqa: F401 - documents the shared surface
    from .tool_model import Assistant

    class V21Assistant(Assistant):
        native_plain = True

        def __init__(self, folder):
            super().__init__(folder, tool_format="qwen")
            policy = read(Path(folder) / "v21.json")
            model, self.tokenizer = load_v21(folder, policy, readout=False)
            self._tool_model = model
            self.reuse_prefix = True

    return V21Assistant(directory)
