"""Greedy decoding through the frozen head with the v3 module conditioned in.

Only the ordinary vocabulary head's complete answer counts as a language result.
The typed state readout is a diagnostic and never supplies the answer.
"""

from __future__ import annotations

import mlx.core as mx


def stop_tokens(frozen):
    tokens = set(frozen.eos or [])
    for text in ("\n",):
        ids = frozen.tokenizer.encode(text)
        if len(ids) == 1:
            tokens.add(ids[0])
    return tokens


def prefill(frozen, module, prompt_ids, slots):
    cache = frozen.model.make_cache()
    hidden = frozen.model.hidden(mx.array([list(prompt_ids)]), cache=cache)
    logits = frozen.model.project(module.condition(hidden, slots))[:, -1]
    return logits, cache


def greedy(frozen, module, prompt_ids, slots, max_tokens=48, stop=None):
    """Return the generated token ids and the logit of the first generated token."""
    stops = stop if stop is not None else stop_tokens(frozen)
    logits, cache = prefill(frozen, module, prompt_ids, slots)
    mx.eval(logits)
    first = logits
    produced = []
    for _ in range(max_tokens):
        token = int(mx.argmax(logits[0]))
        if token in stops:
            break
        produced.append(token)
        hidden = frozen.model.hidden(mx.array([[token]], mx.int32), cache=cache)
        logits = frozen.model.project(module.condition(hidden, slots))[:, -1]
        mx.eval(logits)
    return produced, first


def base_greedy(frozen, prompt_ids, max_tokens=48, stop=None):
    """The untouched ordinary-depth Base path, with no module present at all."""
    stops = stop if stop is not None else stop_tokens(frozen)
    cache = frozen.model.make_cache()
    logits = frozen.model(mx.array([list(prompt_ids)]), cache=cache)[:, -1]
    mx.eval(logits)
    first = logits
    produced = []
    for _ in range(max_tokens):
        token = int(mx.argmax(logits[0]))
        if token in stops:
            break
        produced.append(token)
        logits = frozen.model(mx.array([[token]], mx.int32), cache=cache)[:, -1]
        mx.eval(logits)
    return produced, first


def uncached_logits(frozen, module, prompt_ids, slots, positions=None):
    """Full forward with no cache, for the cached/uncached parity check."""
    ids = mx.array([list(prompt_ids)], mx.int32)
    hidden = frozen.model.hidden(ids)
    logits = frozen.model.project(module.condition(hidden, slots))
    mx.eval(logits)
    if positions is None:
        return logits
    return logits[:, positions]


def decode(frozen, ids):
    return frozen.tokenizer.decode(list(ids))
