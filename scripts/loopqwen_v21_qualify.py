"""Qualify the v2.1 decoder on native MLX before any mechanism fitting."""

from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from loopqwen.calculator_tool import tool
from loopqwen.io import digest, save
from loopqwen.kernels.gdn_backend import select
from loopqwen.ordinary_model import ordinary
from loopqwen.store import Store, load_config
from loopqwen.tool_model import Assistant
from loopqwen.training.optimizers import optimizer
from loopqwen.v21 import (
    audit_trainables,
    install,
)
from scripts.loopqwen_v21_common import MODELS, REPORT, SEED, charged

OUT = REPORT / "decoder"
PROMPTS = (
    "The sum of two and three is four.",
    "A parcel leaves the depot at nine and arrives at the hub at noon after a detour.",
    "In the freight ledger, eleven crates arrive and three are shipped the same day.",
)


def relative(a, b):
    delta = a.astype(mx.float32) - b.astype(mx.float32)
    return {
        "relative_rms": mx.sqrt(mx.mean(delta**2) / mx.mean(b.astype(mx.float32) ** 2)).item(),
        "max_abs": mx.abs(delta).max().item(),
    }


def k1_parity(model, reference, tok):
    rows = []
    for prompt in PROMPTS:
        ids = mx.array([tok.encode(prompt)[:32]])
        reference.span = replace(reference.span, passes=1)
        model.span = replace(model.span, passes=1)
        before = reference(ids).astype(mx.float32)
        after = model(ids).astype(mx.float32)
        mx.eval(before, after)
        rows.append({"prompt": prompt, "tokens": ids.size, **relative(after, before)})
    model.span = replace(model.span, passes=3)
    maximum = max(row["max_abs"] for row in rows)
    if maximum != 0:
        raise ValueError(f"K1 does not equal Base at initialization: {rows}")
    return rows


def cache_equivalence(model, tok):
    rows = []
    ids = mx.array([tok.encode(PROMPTS[1])])
    for passes in (2, 3):
        model.span = replace(model.span, passes=passes)
        full = model(ids).astype(mx.float32)
        mx.eval(full)
        for chunk in (1, 7, 13):
            cache = model.make_cache()
            cache.bind_prefix(ids.tolist()[0])
            parts = []
            for i in range(0, ids.size, chunk):
                part = model(ids[:, i : i + chunk], cache=cache).astype(mx.float32)
                mx.eval(part)
                parts.append(part)
            cached = mx.concatenate(parts, axis=1)
            row = {
                "passes": passes,
                "chunk": chunk,
                "tokens": ids.size,
                "physical_slots": len(cache.slots),
                **relative(cached, full),
            }
            if row["relative_rms"] > 0.05:
                raise ValueError(f"Cached pass mismatch: {row}")
            rows.append(row)
        cache = model.make_cache()
        cache.bind_prefix(ids.tolist()[0])
        first = model(ids, cache=cache)
        mx.eval(first)
        token = mx.argmax(first[:, -1:], axis=-1)
        for _ in range(3):
            first = model(token, cache=cache)
            mx.eval(first)
            token = mx.argmax(first[:, -1:], axis=-1)
        rows.append(
            {
                "passes": passes,
                "incremental": True,
                "prefix_identity": cache.prefix,
                "final_shape": list(first.shape),
            }
        )
        try:
            cache.validate_prefix([1, 2, 3])
        except ValueError:
            rows[-1]["prefix_mismatch_rejected"] = True
        else:
            raise ValueError("Cache accepted a different token prefix")
    model.span = replace(model.span, passes=3)
    return rows


def visit_observation(model, tok):
    model.span = replace(model.span, passes=3)
    ids = mx.array([tok.encode(PROMPTS[0])[:16]])
    events = []
    model.hidden(ids, observer=lambda kind, physical, h: events.append((kind, physical)))
    return {
        "events": events,
        "exits": [p for kind, p in events if kind == "exit"],
        "sites": len(model.sites),
    }


def cost_curve(model, tok):
    rows = []
    prompt = PROMPTS[1]
    ids = mx.array([tok.encode(prompt)[:32]])
    for passes in (1, 2, 3, 4, 6, 8):
        model.span = replace(model.span, passes=passes)
        mx.eval(model(ids))
        mx.reset_peak_memory()
        start = time.monotonic()
        for _ in range(3):
            mx.eval(model(ids))
        seconds = (time.monotonic() - start) / 3
        cache = model.make_cache()
        prefill = model(ids, cache=cache)
        mx.eval(prefill)
        token = mx.argmax(prefill[:, -1:], axis=-1)
        tick = time.monotonic()
        for _ in range(4):
            logits = model(token, cache=cache)
            mx.eval(logits)
            token = mx.argmax(logits[:, -1:], axis=-1)
        decode = (time.monotonic() - tick) / 4
        rows.append(
            {
                "passes": passes,
                "layer_visits_per_token": 24 + 12 * (passes - 1),
                "physical_slots": len(model.sites),
                "forward_32_s": seconds,
                "decode_step_s": decode,
                "peak_bytes": mx.get_peak_memory(),
                "top1": int(mx.argmax(prefill[0, -1])),
            }
        )
    model.span = replace(model.span, passes=3)
    return rows


def loss_at(model, ids, targets, passes):
    _anchor, states = model.pass_states(ids, passes)
    hidden = model.coda(states[-1])
    logits = model.project(hidden).astype(mx.float32)
    return nn.losses.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)
    ).mean()


def gradient_receipt(model, tok):
    text = (
        "One crate and two more crates make three crates in the ledger. "
        "If eleven crates arrive and three are shipped the same day, the ledger "
        "shows eight remaining crates before the evening count."
    )
    ids = mx.array([tok.encode(text)])
    targets = ids[:, 1:]
    inputs = ids[:, :-1]
    model.train()
    rows = []
    for passes in (1, 3):
        model.span = replace(model.span, passes=passes)
        grad_fn = nn.value_and_grad(model, lambda m, x, y, p=passes: loss_at(m, x, y, p))
        value, grads = grad_fn(model, inputs, targets)
        flat = dict(tree_flatten(grads))
        norms = {name: mx.linalg.norm(value) for name, value in flat.items()}
        mx.eval(value, norms)
        norms = {name: float(v.item()) for name, v in norms.items()}
        frozen_hits = [
            name
            for name in norms
            if name.startswith(("text.model.layers.0.", "text.model.layers.1.",
                                "text.model.layers.2.", "text.model.layers.3.",
                                "text.model.layers.16.", "text.model.layers.17.",
                                "text.model.layers.18.", "text.model.layers.19.",
                                "text.model.layers.20.", "text.model.layers.21.",
                                "text.model.layers.22.", "text.model.layers.23.",
                                "text.model.embed_tokens", "text.model.norm"))
        ]
        if frozen_hits:
            raise ValueError("Frozen tensors received gradients: " + str(frozen_hits))
        body = [v for k, v in norms.items() if k.endswith(("lora_a", "lora_b"))]
        body_b = [v for k, v in norms.items() if k.endswith("lora_b")]
        if not all(math.isfinite(v) for v in body) or not all(v > 0 for v in body_b):
            raise ValueError("Missing or nonfinite body gradients")
        rows.append(
            {
                "passes": passes,
                "loss": float(value.item()),
                "body_tensors": len(body),
                "min_body_norm": min(body),
                "max_body_norm": max(body),
                "zero_lora_a_at_initialization": sum(
                    v == 0 for k, v in norms.items() if k.endswith("lora_a")
                ),
                "frozen_parameter_tensors": len(norms) - len(body),
                "frozen_hits": frozen_hits,
            }
        )
    # State supervision must reach the shared readout and the body.
    def readout_loss(m, x):
        hidden = m.pass_states(x, 3)[1][0][:, -1]
        fields = m.state_readout(hidden).astype(mx.float32)
        return nn.losses.cross_entropy(fields[:, :32], mx.array([0])).mean()

    value, grads = nn.value_and_grad(model, readout_loss)(model, inputs[:, :32])
    flat = dict(tree_flatten(grads))
    norms = {name: float(mx.linalg.norm(value).item()) for name, value in flat.items()}
    mx.eval(value)
    readout = {
        "loss": float(value.item()),
        "readout_norm": norms.get("state_readout.projection.weight", 0.0),
        "body_norm": max(
            v for k, v in norms.items() if k.endswith(("lora_a", "lora_b"))
        ),
    }
    if readout["readout_norm"] <= 0 or readout["body_norm"] <= 0:
        raise ValueError("State supervision did not reach the readout and body")
    model.span = replace(model.span, passes=3)
    model.eval()
    return {"endpoint": rows, "state_readout": readout}


def update(model, opt, inputs, targets, step):
    """One deterministic optimizer update at K3."""
    mx.random.seed(SEED + step)
    value, grads = nn.value_and_grad(
        model, lambda m, x, y: loss_at(m, x, y, 3)
    )(model, inputs, targets)
    clipped, norm = optim.clip_grad_norm(grads, 1.0)
    mx.eval(value, norm)
    opt.update(model, clipped)
    mx.eval(model.trainable_parameters(), opt.state)
    return float(value.item()), float(norm.item())


def restart_receipt(model, tok, folder, backbone):
    """Publish a generation with its next gradient, then replay the update exactly."""
    text = (
        "In the freight ledger, eleven crates arrive and three are shipped the same "
        "day. The evening count checks the remaining stock against the delivery note."
    )
    ids = mx.array([tok.encode(text)])
    inputs, targets = ids[:, :-1], ids[:, 1:]
    model.train()
    spec = {
        "learning_rate": 1e-4,
        "weight_decay": 0.01,
        "warmup_fraction": 0.0,
        "steps": 4,
        "schedule": "constant",
    }
    opt = optimizer(spec)
    first = update(model, opt, inputs, targets, 0)
    mx.random.seed(SEED + 1)
    _, next_gradient = nn.value_and_grad(
        model, lambda m, x, y: loss_at(m, x, y, 3)
    )(model, inputs, targets)
    clipped, norm = optim.clip_grad_norm(next_gradient, 1.0)
    mx.eval(clipped, norm)
    folder.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(folder / "adapters.safetensors"),
                        dict(tree_flatten(model.trainable_parameters())))
    mx.save_safetensors(str(folder / "optimizer.safetensors"),
                        dict(tree_flatten(opt.state)))
    mx.save_safetensors(str(folder / "next-gradient.safetensors"),
                        dict(tree_flatten(clipped)))
    save(
        folder / "state.json",
        {
            "step": 1,
            "next_rng_seed": SEED + 1,
            "identity": {"updates": 1},
            "hashes": {
                name: digest(folder / name)
                for name in (
                    "adapters.safetensors",
                    "optimizer.safetensors",
                    "next-gradient.safetensors",
                )
            },
            "next_gradient_norm": float(norm.item()),
        },
    )
    opt.update(model, clipped)
    mx.eval(model.trainable_parameters(), opt.state)
    control = {name: mx.array(value) for name, value in tree_flatten(model.trainable_parameters())}
    control_opt = {name: mx.array(value) for name, value in tree_flatten(opt.state)}
    mx.eval(control, control_opt)

    config = load_config()
    store = Store(config["root"], config)
    lineage = "qualification/decoder-" + str(int(time.time()))
    published = store.publish_generation(
        lineage,
        1,
        {
            name: folder / name
            for name in (
                "adapters.safetensors",
                "optimizer.safetensors",
                "next-gradient.safetensors",
                "state.json",
            )
        },
        {"step": 1, "seed": SEED, "passes": 3},
        keep=2,
    )

    def validate(directory):
        state = json.loads((directory / "state.json").read_text())
        if state["step"] != 1:
            raise ValueError("wrong generation")
        for name, sha in state["hashes"].items():
            if digest(directory / name) != sha:
                raise ValueError("damaged generation")
        return state

    resumed = store.resume_generation(
        lineage, validate, store.root / "working" / ("decoder-resume-" + str(int(time.time())))
    )
    directory = Path(resumed["directory"])
    fresh_base = ordinary(MODELS / "base", require_release=True)[0]
    fresh = install(fresh_base.text, passes=3, seed=SEED)
    select(fresh, "native")
    fresh.train()
    fresh.load_weights(
        list(mx.load(str(directory / "adapters.safetensors")).items()), strict=False
    )
    fresh_opt = optimizer(spec)
    fresh_opt.state = tree_unflatten(
        list(mx.load(str(directory / "optimizer.safetensors")).items())
    )
    replayed = tree_unflatten(
        list(mx.load(str(directory / "next-gradient.safetensors")).items())
    )
    fresh_opt.update(fresh, replayed)
    mx.eval(fresh.trainable_parameters(), fresh_opt.state)
    after_resume = dict(tree_flatten(fresh.trainable_parameters()))
    after_control = dict(tree_flatten(model.trainable_parameters()))
    state_resume = dict(tree_flatten(fresh_opt.state))
    state_control = dict(tree_flatten(opt.state))
    tensor_diff = max(
        float(mx.abs(after_resume[name] - after_control[name]).max())
        for name in after_control
    )
    optimizer_diff = max(
        float(mx.abs(state_resume[name] - state_control[name]).max())
        for name in state_control
    )
    model.eval()
    fresh.eval()
    receipt = {
        "lineage": lineage,
        "generation": published["manifest"],
        "resumed_rolled_back": resumed["rolled_back"],
        "control_step": 2,
        "resumed_step": 2,
        "weight_max_abs_difference": tensor_diff,
        "optimizer_max_abs_difference": optimizer_diff,
        "replayed_gradient_norm": float(norm.item()),
        "step_one_loss": first[0],
        "replay_scope": (
            "The generation stores the exact next-update gradient as a training input. "
            "Resume restores weights and optimizer moments from the store and replays "
            "that update. Recomputed gradients can differ in the last bits on Metal."
        ),
    }
    store.close()
    if tensor_diff != 0 or optimizer_diff != 0:
        raise ValueError(
            f"Native resume is not exact: tensors {tensor_diff}, optimizer {optimizer_diff}"
        )
    return receipt


def callback_receipt(tok):
    fresh_base, _, _ = ordinary(MODELS / "base", require_release=True)
    model = install(fresh_base.text, passes=1, seed=SEED)
    model.eval()
    class V21Live(Assistant):
        native_plain = True

        def __init__(self, directory):
            super().__init__(directory, tool_format="qwen")

    assistant = V21Live(MODELS / "base")
    assistant._tool_model = model
    assistant.tokenizer = tok
    assistant.reuse_prefix = True
    session = assistant.conversation([tool()])
    calls = []

    def guard(*_):
        return None

    result = session.respond(
        "Use the calculator to subtract 18 from 35.",
        max_tokens=160,
        max_turns=3,
        progress=guard,
        reuse_prefix=False,
    )
    for turn in result["turns"]:
        calls.extend(turn.get("observations", []))
        if "observation" in turn:
            calls.append(turn["observation"])
    text = tok.decode([t for turn in result["turns"] for t in turn["token_ids"]])
    receipt = {
        "turns": len(result["turns"]),
        "observations": calls,
        "text": text,
        "status": result.get("status"),
    }
    if not calls:
        raise ValueError("No live callback in the qualification generation")
    return receipt


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with charged("profile", "decoder/qualification") as guard:
        base, tok, _ = ordinary(MODELS / "base", require_release=True)
        mx.eval(base.parameters())
        model = install(base.text, passes=3, seed=SEED)
        select(model, "native")
        audit = audit_trainables(model, OUT / "trainables.json")
        if audit["frozen_violations"] or audit["trainable_parameters"] > 6_000_000:
            raise ValueError("Trainable audit failed")
        parity = k1_parity(model, base, tok)
        guard(force=True)
        cache = cache_equivalence(model, tok)
        visits = visit_observation(model, tok)
        if visits["exits"] != [0, 1, 2] or visits["sites"] != 48:
            raise ValueError("Per-visit state is wrong")
        guard(force=True)
        cost = cost_curve(model, tok)
        gradients = gradient_receipt(model, tok)
        guard(force=True)
        restart = restart_receipt(model, tok, OUT / "restart", base.text)
        callback = callback_receipt(tok)
        result = {
            "passed": True,
            "seed": SEED,
            "base": "exports/standalone-middle-576/base",
            "architecture": {
                "prelude": [0, 4],
                "body": [4, 16],
                "coda": [16, 24],
                "passes": 3,
            },
            "trainable": {k: v for k, v in audit.items() if k != "names"},
            "k1_parity": parity,
            "cache": cache,
            "visits": visits,
            "cost": cost,
            "gradients": gradients,
            "restart": restart,
            "callback": callback,
            "peak_bytes": mx.get_peak_memory(),
        }
        save(OUT / "qualification.json", result)
        print(json.dumps({k: result[k] for k in ("trainable", "k1_parity", "restart")}, indent=1))


if __name__ == "__main__":
    main()
