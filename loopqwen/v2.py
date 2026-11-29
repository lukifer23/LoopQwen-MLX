"""Input-anchored second visit with a zero-initialized readout at the first exit."""

from dataclasses import replace
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.tuner.lora import LoRALinear

from .io import digest, read

PARENT = "e8678f0d74d1eb6779dfea16d6f5677fe12021ad4fa4771317813a336b2a264a"


class MergeVisits(nn.Module):
    def __init__(self, width, rank=32):
        super().__init__()
        self.direction = nn.Linear(width, rank, bias=False)
        self.condition = nn.Linear(width, rank, bias=False)
        self.output = nn.Linear(rank, width, bias=False)
        self.output.weight = mx.zeros_like(self.output.weight)

    def __call__(self, h1, h2):
        before = h1.astype(mx.float32)
        delta = h2.astype(mx.float32) - before
        scale = mx.sqrt(mx.mean(mx.square(before), axis=-1, keepdims=True) + 1e-8)
        features = self.direction(delta / scale)
        gate = mx.sigmoid(self.condition(before / scale))
        return (before + scale * self.output(features * gate)).astype(h1.dtype)


def install(model, passes, seed):
    if passes not in (1, 2) or (model.span.start, model.span.length) != (12, 4):
        raise ValueError("v2 requires the registered middle span and K1 or K2")
    if hasattr(model, "merge_visits"):
        raise ValueError("v2 already installed")
    model.freeze()
    mx.random.seed(seed)
    model.span = replace(model.span, passes=passes)
    model.merge_visits = MergeVisits(model.args.hidden_size)
    for i in (12, 13, 14, 15, 19, 23):
        layer = model.text.layers[i]
        projections = [(layer.mlp, "gate_proj")]
        if i < 16:
            projections.append(
                (layer.linear_attn, "out_proj")
                if layer.is_linear
                else (layer.self_attn, "o_proj")
            )
        for module, name in projections:
            projection = getattr(module, name)
            adapter = LoRALinear.from_base(projection, r=16, scale=2, dropout=0)
            adapter.linear.freeze()
            setattr(module, name, adapter)
    model._generation = object()
    model.eval()
    return model


def load_policy(assistant, folder, spec):
    folder = Path(folder)
    path = folder / "v2.safetensors"
    if (
        digest(folder / "adapters.safetensors") != PARENT
        or digest(path) != spec["v2_weights"]
    ):
        raise ValueError("Unexpected parent or v2 weights")
    model = install(assistant._tool_model, spec["v2_passes"], spec["v2_seed"])
    expected = dict(tree_flatten(model.trainable_parameters()))
    weights = mx.load(str(path))
    if weights.keys() != expected.keys() or any(
        v.shape != expected[k].shape or v.dtype != expected[k].dtype
        for k, v in weights.items()
    ):
        raise ValueError("Invalid v2 tensor inventory")
    model.load_weights(list(weights.items()), strict=False)
    return assistant
