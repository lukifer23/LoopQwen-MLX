"""Generation-based evaluation of the v3 module. Inference only, native MLX.

Every answer is produced by the ordinary frozen vocabulary head with greedy decoding.
The typed readout is recorded as a diagnostic and never supplies an answer. Nothing
here reads teacher-forced states, typed targets or the reference oracle at inference:
the only inputs to a generation are prompt token ids (and, for a resumed episode, the
serialised compact slot state).
"""

from __future__ import annotations

import time

import mlx.core as mx
import numpy as np

from loopqwen.v3 import grade, worlds

POLICY = {"decoding": "greedy", "max_new_tokens": {"exact": 64, "natural": 80, "ordinary": 24}}


def stops_for(frozen, kind):
    stops = set(frozen.eos or [])
    if frozen.tokenizer.eos_token_id is not None:
        stops.add(frozen.tokenizer.eos_token_id)
    if kind == "natural":
        for text in ("\n\n", "\n\n\n"):
            ids = frozen.tokenizer.encode(text)
            if len(ids) == 1:
                stops.add(ids[0])
    else:
        ids = frozen.tokenizer.encode("\n")
        if len(ids) == 1:
            stops.add(ids[0])
        ids = frozen.tokenizer.encode("\n\n")
        if len(ids) == 1:
            stops.add(ids[0])
    return stops


def _prefill(frozen, prompt_ids):
    cache = frozen.model.make_cache()
    hidden = frozen.model.hidden(mx.array([list(prompt_ids)], mx.int32), cache=cache)
    mx.eval(hidden)
    return hidden, cache


def _decode(frozen, module, hidden, cache, slots, max_tokens, stops):
    """Greedy decode through the head with ``slots`` conditioning every position."""
    last = hidden[:, -1:]
    if slots is None:
        logits = frozen.model.project(last)[:, -1]
    else:
        logits = frozen.model.project(module.condition(last, slots))[:, -1]
    out = []
    for _ in range(max_tokens):
        token = int(mx.argmax(logits[0]))
        if token in stops:
            break
        out.append(token)
        step = frozen.model.hidden(mx.array([[token]], mx.int32), cache=cache)
        if slots is None:
            logits = frozen.model.project(step)[:, -1]
        else:
            logits = frozen.model.project(module.condition(step, slots))[:, -1]
        mx.eval(logits)
    return out


def base_generate(frozen, prompt_ids, kind):
    """Untouched Base at ordinary depth: no module object in the path at all."""
    started = time.monotonic()
    hidden, cache = _prefill(frozen, prompt_ids)
    tokens = _decode(frozen, None, hidden, cache, None, POLICY["max_new_tokens"][kind],
                     stops_for(frozen, kind))
    return {"tokens": tokens, "text": frozen.decode(tokens), "seconds": time.monotonic() - started,
            "transitions": 0, "interventions": 0}


def readout_fields(module, slots):
    r = module.readout(slots)
    mx.eval(r)
    if "node" in r and r["node"].shape[-1]:
        node = int(mx.argmax(r["node"][0]))
    else:
        node = None
    return {
        "node": node,
        "stock": [int(v) for v in mx.argmax(r["stock"][0], axis=-1)],
        "price": [int(v) + 1 for v in mx.argmax(r["price"][0], axis=-1)],
        "total": float(r["total"][0]) * 100.0,
    }


def field_match(family, read, gold):
    if family == "routing":
        return read["node"] == ord(gold["node"]) - 65
    return (
        read["stock"] == [int(v) for v in gold["stock"]]
        and read["price"] == [int(v) for v in gold["price"]]
        and int(round(read["total"])) == int(gold["total"])
    )


def generate(frozen, module, prompt_ids, steps, kind, *, mode="normal", start=None,
             record_fields=False, family=None):
    """One module-conditioned generation; returns the text and what actually ran."""
    started = time.monotonic()
    before = module.counters.as_dict()
    hidden, cache = _prefill(frozen, prompt_ids)
    bank = hidden.astype(mx.float32)
    mask = mx.ones(bank.shape[:2], dtype=mx.bool_)
    slots, trail, _ = module.rollout(bank, mask, steps, mode=mode, start=start)
    mx.eval(slots)
    tokens = _decode(frozen, module, hidden, cache, slots, POLICY["max_new_tokens"][kind],
                     stops_for(frozen, kind))
    after = module.counters.as_dict()
    result = {
        "tokens": tokens, "text": frozen.decode(tokens), "seconds": time.monotonic() - started,
        "transitions": after["transitions"] - before["transitions"],
        "interventions": after["interventions"] - before["interventions"],
        "slots": slots,
    }
    if record_fields:
        result["fields"] = [readout_fields(module, t) for t in trail[1:]]
    return result


def prefix_state(frozen, module, prefix_ids, steps):
    """First half of an interrupted episode. Returns (serialised state, readouts)."""
    hidden = frozen.model.hidden(mx.array([list(prefix_ids)], mx.int32))
    bank = hidden.astype(mx.float32)
    mask = mx.ones(bank.shape[:2], dtype=mx.bool_)
    slots, trail, _ = module.rollout(bank, mask, steps)
    mx.eval(slots)
    return module.serialize(slots), [readout_fields(module, t) for t in trail[1:]]


def slot_influence(module, own, donor):
    """How much replacing each single slot with the donor's moves the typed readout."""
    def logits(slots):
        r = module.readout(slots)
        return mx.concatenate(
            [r["node"], r["stock"].reshape(1, -1), r["price"].reshape(1, -1), r["total"][:, None]],
            axis=-1,
        )

    base = logits(own)
    gains = []
    for s in range(module.slots):
        patched = mx.concatenate(
            [own[:, :s], donor[:, s : s + 1], own[:, s + 1 :]], axis=1
        )
        gains.append(float(mx.sum(mx.abs(logits(patched) - base))))
    return gains


def patch(own, donor, chosen):
    rows = [donor[:, s : s + 1] if s in chosen else own[:, s : s + 1] for s in range(own.shape[1])]
    return mx.concatenate(rows, axis=1)


def noise_like(own, donor, seed):
    """Gaussian noise whose L2 norm equals the size of the donor swap."""
    size = float(mx.sqrt(mx.sum((donor - own) ** 2)))
    rng = np.random.default_rng(seed)
    z = rng.normal(size=own.shape).astype("float32")
    z *= size / max(float(np.linalg.norm(z)), 1e-9)
    return own + mx.array(z)


# ------------------------------------------------------------- statistics
def paired_bootstrap(a, b, units, reps=10_000, seed=31027, alpha=0.05):
    """Mean(a-b) with a percentile interval, resampling whole ``units`` (clusters)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    index = {}
    for i, u in enumerate(units):
        index.setdefault(u, []).append(i)
    clusters = [np.array(v) for v in index.values()]
    d = a - b
    sums = np.array([d[c].sum() for c in clusters])
    sizes = np.array([len(c) for c in clusters])
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(clusters), size=(reps, len(clusters)))
    estimate = sums[draw].sum(1) / sizes[draw].sum(1)
    return {
        "diff": float(d.mean()), "lo": float(np.quantile(estimate, alpha / 2)),
        "hi": float(np.quantile(estimate, 1 - alpha / 2)), "units": len(clusters),
        "n": int(len(d)),
    }


def rate(values, units=None, reps=10_000, seed=31027):
    values = np.asarray(values, float)
    out = {"rate": float(values.mean()), "n": int(len(values))}
    if units is not None:
        out["ci"] = paired_bootstrap(values, np.zeros_like(values), units, reps, seed)
        out["lo"], out["hi"] = out["ci"]["lo"], out["ci"]["hi"]
    return out


# ------------------------------------------------------------ ordinary panel
ORDINARY = [
    ("Name the capital of Italy.\nAnswer:\n", "rome"),
    ("Name the capital of Canada.\nAnswer:\n", "ottawa"),
    ("Name the capital of Egypt.\nAnswer:\n", "cairo"),
    ("Name the capital of Spain.\nAnswer:\n", "madrid"),
    ("Name the capital of Germany.\nAnswer:\n", "berlin"),
    ("Name the capital of Kenya.\nAnswer:\n", "nairobi"),
    ("Name the capital of Peru.\nAnswer:\n", "lima"),
    ("Name the capital of Norway.\nAnswer:\n", "oslo"),
    ("What is the chemical symbol for gold?\nAnswer:\n", "au"),
    ("What is the chemical symbol for sodium?\nAnswer:\n", "na"),
    ("What is the chemical symbol for iron?\nAnswer:\n", "fe"),
    ("What is 7 times 8?\nAnswer:\n", "56"),
    ("What is 12 plus 15?\nAnswer:\n", "27"),
    ("What is 9 times 9?\nAnswer:\n", "81"),
    ("What is 100 minus 37?\nAnswer:\n", "63"),
    ("How many sides does a hexagon have?\nAnswer:\n", "6"),
    ("How many days are in a week?\nAnswer:\n", "7"),
    ("How many minutes are in an hour?\nAnswer:\n", "60"),
    ("What colour do you get by mixing blue and yellow?\nAnswer:\n", "green"),
    ("Which planet is closest to the sun?\nAnswer:\n", "mercury"),
    ("Which planet is known as the red planet?\nAnswer:\n", "mars"),
    ("What is the largest ocean on Earth?\nAnswer:\n", "pacific"),
    ("What is the freezing point of water in Celsius?\nAnswer:\n", "0"),
    ("What language is primarily spoken in Brazil?\nAnswer:\n", "portuguese"),
    ("Who wrote the play Romeo and Juliet?\nAnswer:\n", "shakespeare"),
    ("What is the opposite of hot?\nAnswer:\n", "cold"),
    ("What is the plural of mouse?\nAnswer:\n", "mice"),
    ("What is the past tense of the verb go?\nAnswer:\n", "went"),
    ("Which animal is known as the king of the jungle?\nAnswer:\n", "lion"),
    ("What gas do humans need to breathe to live?\nAnswer:\n", "oxygen"),
    ("What is the square root of 64?\nAnswer:\n", "8"),
    ("Which continent is Egypt in?\nAnswer:\n", "africa"),
    ("What is the first month of the year?\nAnswer:\n", "january"),
    ("How many legs does a spider have?\nAnswer:\n", "8"),
    ("What is the currency of Japan?\nAnswer:\n", "yen"),
    ("What is H2O commonly called?\nAnswer:\n", "water"),
    ("What do bees make?\nAnswer:\n", "honey"),
    ("What is the capital of Greece?\nAnswer:\n", "athens"),
    ("What is 3 cubed?\nAnswer:\n", "27"),
    ("What shape has three sides?\nAnswer:\n", "triangle"),
    ("Which season comes after winter?\nAnswer:\n", "spring"),
]


def ordinary_correct(gold, text):
    return gold in text.lower()
