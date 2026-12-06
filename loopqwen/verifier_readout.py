"""Extract the deployed answer checker's native hidden row alongside its logit margin."""

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

from .episodic import project


def cached_row(model, ids, labels):
    cache = make_prompt_cache(model)
    for offset in range(0, len(ids), 192):
        states = model.hidden(mx.array([ids[offset : offset + 192]]), cache=cache)
        mx.eval(states[:, -1], [layer.state for layer in cache])
    last = states[:, -1]
    logits = project(model.text, last)[0, mx.array(labels)].astype(mx.float32)
    return last[0].astype(mx.float32), logits[1] - logits[0]


def cached_rows(model, inputs, labels):
    rows = [cached_row(model, ids, labels) for ids in inputs]
    return mx.stack([r[0] for r in rows]), mx.stack([r[1] for r in rows])
