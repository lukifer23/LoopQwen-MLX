"""Frozen Base feature extraction and the on-disk v3 feature cache.

The pinned backbone is frozen, so its output for a fixed token sequence is a
constant. v3 therefore runs the ordinary causal prefill **once** per example and
reuses two things:

``evidence``
    post-final-norm hidden states at every prompt position. The read-only bank the
    transition queries. It is derived from prompt tokens only, so it can never
    contain gold state, answer tokens or verifier output.

``target``
    post-final-norm hidden states at the positions that predict each answer token.
    The bridge correction is added to these before the frozen head. Because the
    bridge sits *after* the decoder and is never fed back into it, these states do
    not depend on the module at all.

Everything here is inference-only. No gradient is built and the backbone is never
modified.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from loopqwen.hardware import require_metal
from loopqwen.io import read, save
from loopqwen.ordinary_model import ordinary
from loopqwen.worker import acquire

BASE = Path("exports/standalone-middle-576/base")
MAX_PROMPT = 768
MAX_ANSWER = 96


class Frozen:
    """The certified Base text model and tokenizer, loaded once per process."""

    def __init__(self, directory=BASE):
        require_metal()
        acquire()
        model, tokenizer, revision = ordinary(directory, require_release=True)
        model.eval()
        self.model = model
        self.text = model.text
        self.tokenizer = tokenizer
        self.revision = revision
        self.hidden_size = model.args.hidden_size
        self.eos = [model.args.eos_token_id] if hasattr(model.args, "eos_token_id") else []

    def encode(self, prompt, answer):
        prompt_ids = self.tokenizer.encode(prompt)
        answer_ids = self.tokenizer.encode(answer)
        if len(prompt_ids) > MAX_PROMPT:
            raise ValueError(f"prompt of {len(prompt_ids)} tokens exceeds {MAX_PROMPT}")
        if len(answer_ids) > MAX_ANSWER:
            raise ValueError(f"answer of {len(answer_ids)} tokens exceeds {MAX_ANSWER}")
        return prompt_ids, answer_ids

    def decode(self, ids):
        return self.tokenizer.decode(list(ids))

    def forward_padded(self, sequences):
        """Batched frozen prefill. Padding is appended, so earlier positions are exact."""
        lengths = [len(s) for s in sequences]
        width = max(lengths)
        pad = self.tokenizer.eos_token_id if self.eos else 0
        rows = [list(s) + [pad] * (width - len(s)) for s in sequences]
        hidden = self.model.hidden(mx.array(rows, mx.int32))
        return hidden, lengths

    def example(self, prompt_ids, answer_ids):
        """Return the evidence bank and target states for one example."""
        sequence = list(prompt_ids) + list(answer_ids[:-1])
        hidden, _ = self.forward_padded([sequence])
        mx.eval(hidden)
        start = len(prompt_ids)
        evidence = hidden[0, :start]
        target = hidden[0, start - 1 : start - 1 + len(answer_ids)]
        mx.eval(evidence, target)
        return evidence, target


# ------------------------------------------------------------------ the cache
class Writer:
    """Append-only feature cache: two flat arrays plus a JSON index."""

    def __init__(self, directory, hidden=1024):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.hidden = hidden
        self.evidence = (self.directory / "evidence.npy").open("wb+")
        self.targets = (self.directory / "targets.npy").open("wb+")
        self.rows = []
        self.ev_positions = 0
        self.tgt_positions = 0

    def add(self, key, evidence, target, answer_ids, meta=None):
        ev = np.array(evidence.astype(mx.float32), dtype=np.float32, copy=True)
        tg = np.array(target.astype(mx.float32), dtype=np.float32, copy=True)
        ev.tofile(self.evidence)
        tg.tofile(self.targets)
        self.rows.append(
            {
                "key": key,
                "ev_start": self.ev_positions,
                "ev_len": int(ev.shape[0]),
                "tgt_start": self.tgt_positions,
                "tgt_len": int(tg.shape[0]),
                "answer_ids": [int(v) for v in answer_ids],
                **(meta or {}),
            }
        )
        self.ev_positions += int(ev.shape[0])
        self.tgt_positions += int(tg.shape[0])
        return self.rows[-1]

    def close(self):
        self.evidence.close()
        self.targets.close()
        save(self.directory / "index.json", {
            "hidden": self.hidden,
            "examples": len(self.rows),
            "evidence_positions": self.ev_positions,
            "target_positions": self.tgt_positions,
            "rows": self.rows,
        })


class Cache:
    """Read-only memory-mapped access to a feature cache directory."""

    def __init__(self, directory):
        self.directory = Path(directory)
        body = read(self.directory / "index.json")
        self.hidden = body["hidden"]
        self.rows = body["rows"]
        self.by_key = {row["key"]: row for row in self.rows}
        self.evidence = np.memmap(
            self.directory / "evidence.npy", dtype=np.float32, mode="r",
            shape=(body["evidence_positions"], self.hidden),
        )
        self.targets = np.memmap(
            self.directory / "targets.npy", dtype=np.float32, mode="r",
            shape=(body["target_positions"], self.hidden),
        )
        self.meta = {k: v for k, v in body.items() if k != "rows"}

    def __len__(self):
        return len(self.rows)

    def previous_token(self, row):
        """The prompt token immediately before the first answer token."""
        return row.get("last_prompt_id")

    def batch(self, keys):
        rows = [self.by_key[key] for key in keys]
        width = max(row["ev_len"] for row in rows)
        depth = max(row["tgt_len"] for row in rows)
        evidence = np.zeros((len(rows), width, self.hidden), dtype=np.float32)
        mask = np.zeros((len(rows), width), dtype=bool)
        target = np.zeros((len(rows), depth, self.hidden), dtype=np.float32)
        labels = np.zeros((len(rows), depth), dtype=np.int32)
        lengths = np.zeros((len(rows), depth), dtype=np.int32)
        for i, row in enumerate(rows):
            e = self.evidence[row["ev_start"] : row["ev_start"] + row["ev_len"]]
            evidence[i, : row["ev_len"]] = e
            mask[i, : row["ev_len"]] = True
            t = self.targets[row["tgt_start"] : row["tgt_start"] + row["tgt_len"]]
            target[i, : row["tgt_len"]] = t
            labels[i, : row["tgt_len"]] = row["answer_ids"]
            lengths[i] = row["tgt_len"]
        return {
            "keys": list(keys),
            "rows": rows,
            "evidence": mx.array(evidence),
            "mask": mx.array(mask),
            "target": mx.array(target),
            "labels": mx.array(labels),
            "lengths": lengths,
        }


def network_identity(frozen, path=None):
    from loopqwen.io import digest
    from loopqwen.ordinary_model import CERTIFIED_INVENTORY

    body = {
        "release": str(BASE),
        "revision": frozen.revision,
        "inventory": CERTIFIED_INVENTORY,
        "inventory_digest": digest(BASE / "tool-export-files.json"),
        "provenance_digest": digest(BASE / "provenance.json"),
        "weights_digest": digest(BASE / "model.safetensors"),
        "hidden_size": frozen.hidden_size,
    }
    if path:
        save(path, body)
    return body
