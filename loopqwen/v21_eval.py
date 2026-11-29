"""Greedy probing, answer parsing and paired bootstrap for v2.1 world panels."""

from __future__ import annotations

import random
import re
from dataclasses import replace

import mlx.core as mx
from mlx import nn

STOP = (248044, 248046)
FINAL = re.compile(r"FINAL\s*:\s*(.*)", re.IGNORECASE | re.DOTALL)
NUMBER = re.compile(r"-?\d+")


def generate(model, prompt_ids, max_tokens=24, stop=STOP):
    cache = model.make_cache()
    logits = model(mx.array([prompt_ids]), cache=cache)
    mx.eval(logits)
    produced = []
    for _ in range(max_tokens):
        token = int(mx.argmax(logits[0, -1]))
        if token in stop:
            break
        produced.append(token)
        logits = model(mx.array([[token]]), cache=cache)
        mx.eval(logits)
    return produced


def tail(text):
    found = FINAL.findall(text)
    return (found[-1] if found else text).strip()


def parse(family, text, instance):
    body = tail(text)
    if family == "routing":
        labels = instance["nodes"]
        for label in sorted(labels, key=len, reverse=True):
            if re.search(rf"(?<![A-Za-z]){re.escape(label)}(?![A-Za-z])", body):
                return label
        return body.strip(" .;:\n")
    if family == "ledger":
        stock = re.search(r"stock\s*[=:]\s*(-?\d+)", body, re.IGNORECASE)
        total = re.search(r"total\s*[=:]\s*(-?\d+)", body, re.IGNORECASE)
        if stock is None or total is None:
            values = NUMBER.findall(body)
            if len(values) >= 2:
                return f"stock={values[-2]}; total={values[-1]}"
            return body.strip()
        return f"stock={stock.group(1)}; total={total.group(1)}"
    names = [entity["name"] for entity in instance["entities"]]
    upper = body.upper()
    if "INFEASIBLE" in upper or "NOT FEASIBLE" in upper or "UNBALANCED" in upper:
        return "INFEASIBLE"
    found = {}
    for name in names:
        match = re.search(rf"{re.escape(name)}\s*[=:]\s*(\d+)", body, re.IGNORECASE)
        if match:
            found[name] = match.group(1)
    if len(found) == 4:
        return "FEASIBLE " + ", ".join(f"{name}={found[name]}" for name in names)
    return body.strip()


def matched(expected, parsed, missing=False):
    if missing or expected == "UNANSWERABLE":
        text = parsed.casefold()
        return any(
            cue in text
            for cue in ("unanswerable", "cannot", "missing", "not enough", "unknown")
        )
    return re.sub(r"\s+", "", expected).casefold() == re.sub(r"\s+", "", parsed).casefold()


def accuracy(rows, tokenizer, outputs):
    counts = {}
    for row, output in zip(rows, outputs, strict=True):
        text = tokenizer.decode(output)
        parsed = parse(row["family"], text, row["instance"])
        ok = matched(row["expected"], parsed, row.get("missing", False))
        key = (row["family"], row["transitions"], row["style"])
        entry = counts.setdefault(key, {"correct": 0, "total": 0})
        entry["correct"] += int(ok)
        entry["total"] += 1
    return counts


def paired_bootstrap(pairs, *, draws=10000, seed=21027):
    """Percentile interval for a paired difference over independent clusters."""
    rng = random.Random(seed)
    values = list(pairs)
    if not values:
        return {"mean": 0.0, "low": 0.0, "high": 0.0, "n": 0}
    samples = []
    for _ in range(draws):
        chosen = [values[rng.randrange(len(values))] for _ in values]
        samples.append(sum(chosen) / len(chosen))
    samples.sort()
    mean = sum(values) / len(values)
    return {
        "mean": mean,
        "low": samples[int(0.025 * draws)],
        "high": samples[int(0.975 * draws) - 1],
        "n": len(values),
    }


def answer_logprob(model, prompt_ids, answer_ids, passes, patch=None):
    ids = list(prompt_ids) + list(answer_ids[:-1])
    model.span = replace(model.span, passes=passes)
    _anchor, states = model.pass_states(mx.array([ids]), passes, patch=patch)
    hidden = model.coda(states[passes - 1])[:, len(prompt_ids) - 1 :]
    logits = model.project(hidden)[0].astype(mx.float32)
    logp = nn.log_softmax(logits, axis=-1)
    values = [float(logp[index, token]) for index, token in enumerate(answer_ids)]
    return sum(values) / len(values)


def quick_signal(model, tokenizer, rows, *, limit_per_family=12):
    """Development-only early signal: pooled K1 < K2 < K3 and K3 above 50%."""
    selected = []
    for family in ("routing", "ledger", "power"):
        chosen = [row for row in rows if row["family"] == family and row["transitions"] == 3]
        selected.extend(chosen[:limit_per_family])
    table = {}
    for passes in (1, 2, 3):
        model.span = replace(model.span, passes=passes)
        outputs = []
        for row in selected:
            outputs.append(
                tokenizer.decode(generate(model, row["prompt_ids"], max_tokens=24))
            )
        correct = 0
        per_family = {}
        for row, text in zip(selected, outputs, strict=True):
            parsed = parse(row["family"], text, row["instance"])
            ok = matched(row["expected"], parsed, row.get("missing", False))
            correct += int(ok)
            entry = per_family.setdefault(row["family"], {"correct": 0, "total": 0})
            entry["correct"] += int(ok)
            entry["total"] += 1
        table[passes] = {
            "pooled": correct / len(selected),
            "per_family": per_family,
            "correct": correct,
            "total": len(selected),
        }
    signal = (
        table[1]["pooled"] < table[2]["pooled"] < table[3]["pooled"]
        and table[3]["pooled"] > 0.5
    )
    return {"monotone": signal, "table": table, "n": len(selected)}
