"""Serve fixed-width and explicitly rank-expanded releases on the same native decoder."""

from pathlib import Path

import mlx.core as mx
from huggingface_hub import try_to_load_from_cache
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import load
from mlx_lm.tuner.lora import LoRALinear

from .generalist import load_native
from .io import digest, read


def load_for_service(*, candidate, weights=None, bits=None):
    meta = read(weights.with_suffix(".json")) if weights is not None else {}
    if meta.get("parameterization") == "rank-modulation-v1":
        from .rank_modulation import restore

        if not candidate:
            raise ValueError("Rank modulation requires a recurrent reader")
        return restore(weights, bits)
    if "expanded_ranks" not in meta:
        return load_native(candidate=candidate, weights=weights, bits=bits)
    if not candidate or digest(weights) != meta["sha256"]:
        raise ValueError("Expanded release identity differs")
    model, tok = load_native(candidate=True)
    expected = dict(tree_flatten(model.trainable_parameters()))
    values = mx.load(str(weights))
    if values.keys() != expected.keys():
        raise ValueError("Expanded release parameter names differ")
    ranks = meta["expanded_ranks"]
    sites = {k.removesuffix(".lora_a") for k in expected if k.endswith(".lora_a")}
    if not ranks or not set(ranks) <= sites or any(r != 48 for r in ranks.values()):
        raise ValueError("Unsupported expanded projection sites or ranks")
    for key, original in expected.items():
        shape = list(original.shape)
        site, _, factor = key.rpartition(".")
        if site in ranks:
            shape[1 if factor == "lora_a" else 0] = ranks[site]
        if list(values[key].shape) != shape or values[key].dtype != original.dtype:
            raise ValueError(f"Expanded release shape or precision differs for {key}")
    model.load_weights(list(values.items()), strict=False)
    if bits:
        replacements = [
            (name, layer.fuse())
            for name, layer in model.text.named_modules()
            if isinstance(layer, LoRALinear)
        ]
        model.text.update_modules(tree_unflatten(replacements))
        nn.quantize(model.text, group_size=64, bits=bits)
    model.eval()
    mx.eval(model.parameters())
    return model, tok


def load_instruction_q4():
    """Load and quantize the exact public instruction checkpoint used in deployment comparisons."""
    from .hardware import require_metal
    from .middle_depth import INSTRUCTION_REV, INSTRUCTION_SHA, SHARD
    from .worker import acquire

    acquire()
    require_metal()
    shard = try_to_load_from_cache("Qwen/Qwen3.5-0.8B", SHARD, revision=INSTRUCTION_REV)
    if not isinstance(shard, str) or digest(Path(shard)) != INSTRUCTION_SHA:
        raise ValueError(f"Install Qwen/Qwen3.5-0.8B at {INSTRUCTION_REV}")
    upstream, tokenizer = load(str(Path(shard).parent))
    model = upstream.language_model
    nn.quantize(model, group_size=64, bits=4)
    model.eval()
    mx.eval(model.parameters())
    return model, tokenizer, INSTRUCTION_SHA


def load_instruction_4b(directory):
    """Open the already quantized practical reader from its local MLX snapshot."""
    from .hardware import require_metal
    from .worker import acquire

    acquire()
    require_metal()
    expected = {
        "model.safetensors": "5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db",
        "config.json": "f3efc81b2ea8d96a45301037d3ccccbcccdef44a961845c87f286aaddbc6eaaa",
        "model.safetensors.index.json": "52e534c41f7b97708329c85f762e5882bf48bd5955a422c6ae74eba321e6048a",
        "tokenizer.json": "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4",
        "tokenizer_config.json": "e98f1901ac6f0adff67b1d540bfa0c36ac1a0cf59eb72ed78146ef89aafa1182",
        "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    }
    if {p.name for p in directory.glob("*.safetensors")} != {"model.safetensors"}:
        raise ValueError("Expected the single pinned Qwen3.5-4B-4bit tensor")
    for name, sha in expected.items():
        if digest(directory / name) != sha:
            raise ValueError(f"Practical instruction checkpoint differs at {name}")
    model, tokenizer = load(str(directory))
    text = getattr(model, "language_model", model)
    text.eval()
    mx.eval(text.parameters())
    return text, tokenizer, expected["model.safetensors"]
