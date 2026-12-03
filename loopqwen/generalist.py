"""A shared late attention visit with learned residual scale on native Qwen3.5."""

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.tuner.lora import LoRALinear

from .episodic import project
from .hardware import require_metal
from .io import digest, read
from .kernels.gdn_backend import TrainingGDN
from .model_loader import local_snapshot
from .procedure_depth import ADAPTER_KEYS
from .worker import acquire


class Generalist(nn.Module):
    def __init__(self, text):
        super().__init__()
        self.text = text
        self.gate = mx.array(0.0)
        text.freeze()
        for i, layer in enumerate(text.layers):
            if layer.is_linear:
                object.__setattr__(layer.linear_attn, "__class__", TrainingGDN)
            if i >= 12:
                layer.update_modules(
                    tree_unflatten(
                        [
                            (key, LoRALinear.from_base(child, r=16, scale=2, dropout=0))
                            for key, child in layer.named_modules()
                            if key in ADAPTER_KEYS
                        ]
                    )
                )

    @property
    def layers(self):
        layers = self.text.layers
        return [*layers[:20], layers[19], *layers[20:]]

    def make_cache(self):
        return [ArraysCache(size=2) if l.is_linear else KVCache() for l in self.layers]

    def hidden(self, tokens, cache=None):
        m = self.text.model
        h = m.embed_tokens(tokens)
        states = [None] * len(self.layers) if cache is None else cache
        if len(states) != len(self.layers):
            raise ValueError("invalid recurrent cache")
        att = create_attention_mask(h, states[m.fa_idx])
        ssm = create_ssm_mask(h, states[m.ssm_idx])
        for i, (layer, state) in enumerate(zip(self.layers, states, strict=True)):
            update = layer(h, mask=ssm if layer.is_linear else att, cache=state)
            h = (
                h + mx.tanh(self.gate).astype(h.dtype) * (update - h)
                if i == 20
                else update
            )
        return m.norm(h)

    def __call__(self, inputs, cache=None):
        return project(self.text, self.hidden(inputs, cache))


def load_native(*, candidate, weights=None, bits=None, seed=12031):
    acquire()
    require_metal()
    root = Path(local_snapshot())
    if root.name != "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68":
        raise ValueError("unexpected donor revision")
    upstream, tokenizer = load(str(root))
    text = upstream.language_model
    mx.random.seed(seed)
    model = Generalist(text) if candidate else text
    if weights is not None:
        meta = read(weights.with_suffix(".json"))
        if digest(weights) != meta["sha256"]:
            raise ValueError("release digest mismatch")
        values = mx.load(str(weights))
        expected = dict(tree_flatten(model.trainable_parameters()))
        if values.keys() != expected.keys() or any(
            v.shape != expected[k].shape for k, v in values.items()
        ):
            raise ValueError("invalid adapter schema")
        model.load_weights(list(values.items()), strict=False)
    if bits:
        if candidate:
            replacements = [
                (n, v.fuse())
                for n, v in text.named_modules()
                if isinstance(v, LoRALinear)
            ]
            text.update_modules(tree_unflatten(replacements))
        nn.quantize(text, group_size=64, bits=bits)
    model.eval()
    mx.eval(model.parameters())
    return model, tokenizer
