"""Modulate a frozen recurrent reader's low-rank directions in native MLX."""

import math
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.tuner.lora import LoRALinear

from .generalist import load_native
from .io import digest, read


class ModulatedLinear(nn.Module):
    def __init__(self, adapter, mode):
        super().__init__()
        self.linear = adapter.fuse()
        self.basis_in = adapter.lora_a
        self.basis_out = adapter.lora_b
        self.scale = adapter.scale
        self.mode = mode
        rank = self.basis_in.shape[1]
        if (
            rank != 16
            or self.basis_out.shape[0] != rank
            or mode not in {"static", "conditional"}
        ):
            raise ValueError("Unexpected frozen rank or modulation mode")
        self.mix = mx.zeros((rank, rank), dtype=mx.float32)
        self.diagonal_only = False

    def __call__(self, x):
        parent = self.linear(x)
        u = x @ self.basis_in
        m = self.mix
        b = mx.diag(m)
        off = m - mx.diag(b)
        if self.diagonal_only:
            d = u * mx.tanh(b)
        elif self.mode == "static":
            d = u * mx.tanh(b) + (u @ mx.tanh(off)) / math.sqrt(15)
        else:
            normalized = mx.fast.rms_norm(u.astype(mx.float32), None, 1e-6)
            d = u * mx.tanh(b + (normalized @ off) / math.sqrt(15))
        return parent + (self.scale * (d @ self.basis_out)).astype(x.dtype)


def build(parent, mode):
    model, tok = load_native(candidate=True, weights=parent)
    replacements = [
        (name, ModulatedLinear(layer, mode))
        for name, layer in model.text.named_modules()
        if isinstance(layer, LoRALinear)
    ]
    if len(replacements) != 66:
        raise ValueError("Unexpected number of frozen adapter sites")
    model.text.update_modules(tree_unflatten(replacements))
    nn.quantize(model.text, group_size=64, bits=8)
    model.freeze()
    for _, layer in replacements:
        layer.unfreeze(keys=["mix"], recurse=False)
    trainable = dict(tree_flatten(model.trainable_parameters()))
    if len(trainable) != 66 or any(
        not k.endswith(".mix") or v.shape != (16, 16) for k, v in trainable.items()
    ):
        raise ValueError("Unexpected trainable parameter set")
    model.eval()
    mx.eval(model.parameters())
    return model, tok


def restore(weights, bits):
    meta = read(weights.with_suffix(".json"))
    parent_name = meta["parent_file"]
    if (
        bits != 8
        or Path(parent_name).name != parent_name
        or digest(weights) != meta["sha256"]
        or meta["parameterization"] != "rank-modulation-v1"
    ):
        raise ValueError("Different rank-modulated release or service precision")
    parent = weights.parent / parent_name
    if digest(parent) != meta["parent_sha256"]:
        raise ValueError("Rank-modulation parent differs")
    model, tok = build(parent, meta["modulation"])
    required = dict(tree_flatten(model.trainable_parameters()))
    tensors = mx.load(str(weights))
    if tensors.keys() != required.keys() or any(
        v.dtype != mx.float32 or v.shape != required[k].shape
        for k, v in tensors.items()
    ):
        raise ValueError("Invalid rank-modulation tensor schema")
    model.load_weights(list(tensors.items()), strict=False)
    mx.eval(model.parameters())
    return model, tok
