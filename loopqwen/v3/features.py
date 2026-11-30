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
        mx.set_default_device(mx.gpu)
        if mx.default_device() != mx.gpu:
            raise RuntimeError(f"v3 requires the Metal GPU, got {mx.default_device()}")
        require_metal()
        self.device = str(mx.default_device())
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
        return self.examples([(prompt_ids, answer_ids)])[0]

    def examples(self, pairs, width=8):
        """Evidence and target states for many (prompt_ids, answer_ids) pairs.

        Sequences are length-sorted and run in padded batches. Padding is appended to a
        causal model, so every position before a row's own end is exact. An answer with
        no tokens yields an evidence bank and an empty target.
        """
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        out = [None] * len(pairs)
        for start in range(0, len(order), width):
            chunk = order[start : start + width]
            sequences = [
                list(pairs[i][0]) + list(pairs[i][1][:-1]) if pairs[i][1] else list(pairs[i][0])
                for i in chunk
            ]
            hidden, _ = self.forward_padded(sequences)
            mx.eval(hidden)
            for row, i in enumerate(chunk):
                prompt_ids, answer_ids = pairs[i]
                begin = len(prompt_ids)
                evidence = hidden[row, :begin]
                target = hidden[row, begin - 1 : begin - 1 + len(answer_ids)]
                mx.eval(evidence, target)
                out[i] = (evidence, target)
        return out


# ------------------------------------------------------------------ the cache
def _sha256(path, block=1 << 24):
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(block):
            h.update(chunk)
    return h.hexdigest()


class CacheError(RuntimeError):
    pass


class Writer:
    """Restart-safe feature cache writer.

    Rows are appended to a *staging* generation. ``checkpoint()`` flushes the payloads
    and records the exact byte offsets and rows done, so an interrupted build resumes
    from the last checkpoint. ``publish()`` validates completeness, unique keys, file
    sizes, digests and identity, renames the staging directory to its final generation
    name and only then atomically repoints ``CURRENT.json``. A published generation is
    never modified, and the previously published generation is left in place.
    """

    def __init__(self, root, identity, expected_keys, hidden=1024):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.identity = identity
        self.expected = list(expected_keys)
        self.hidden = hidden
        self.tag = identity["tag"]
        self.staging = self.root / f".staging-{self.tag}"
        self.final = self.root / f"gen-{self.tag}"
        self.rows = []
        self.ev_positions = 0
        self.tgt_positions = 0
        self.resumed = False
        if self.final.is_dir():
            raise CacheError(f"generation {self.final.name} is already published")
        self.staging.mkdir(exist_ok=True)
        progress = self.staging / "progress.json"
        ev, tg = self.staging / "evidence.npy", self.staging / "targets.npy"
        if progress.is_file():
            state = read(progress)
            if state["identity"] != identity:
                raise CacheError("staging belongs to a different identity; refusing to resume")
            self.rows = state["rows"]
            self.ev_positions = state["ev_positions"]
            self.tgt_positions = state["tgt_positions"]
            self.resumed = True
            for path, size in ((ev, self.ev_positions), (tg, self.tgt_positions)):
                want = size * hidden * 4
                if not path.is_file() or path.stat().st_size < want:
                    raise CacheError(f"staging payload {path.name} is shorter than its checkpoint")
                with path.open("r+b") as handle:
                    handle.truncate(want)
            mode = "ab"
        else:
            mode = "wb"
        self.evidence = ev.open(mode)
        self.targets = tg.open(mode)

    def done(self):
        return {row["key"] for row in self.rows}

    def add(self, key, evidence, target, answer_ids, meta=None):
        if key in self.done_cache():
            raise CacheError(f"duplicate key {key}")
        ev = np.array(evidence.astype(mx.float32), dtype=np.float32, copy=True)
        tg = np.array(target.astype(mx.float32), dtype=np.float32, copy=True).reshape(-1, self.hidden)
        ev.tofile(self.evidence)
        tg.tofile(self.targets)
        self.rows.append({
            "key": key, "ev_start": self.ev_positions, "ev_len": int(ev.shape[0]),
            "tgt_start": self.tgt_positions, "tgt_len": int(tg.shape[0]),
            "answer_ids": [int(v) for v in answer_ids], **(meta or {}),
        })
        self._keys.add(key)
        self.ev_positions += int(ev.shape[0])
        self.tgt_positions += int(tg.shape[0])
        return self.rows[-1]

    @property
    def _keys(self):
        if not hasattr(self, "_key_set"):
            self._key_set = {row["key"] for row in self.rows}
        return self._key_set

    def done_cache(self):
        return self._keys

    def checkpoint(self):
        self.evidence.flush()
        self.targets.flush()
        import os

        os.fsync(self.evidence.fileno())
        os.fsync(self.targets.fileno())
        save(self.staging / "progress.json", {
            "identity": self.identity, "rows": self.rows,
            "ev_positions": self.ev_positions, "tgt_positions": self.tgt_positions,
        })

    def publish(self):
        import os

        self.checkpoint()
        self.evidence.close()
        self.targets.close()
        keys = [row["key"] for row in self.rows]
        if len(keys) != len(set(keys)):
            raise CacheError("duplicate keys")
        missing = set(self.expected) - set(keys)
        extra = set(keys) - set(self.expected)
        if missing or extra:
            raise CacheError(f"incomplete cache: {len(missing)} missing, {len(extra)} unexpected")
        for name, positions in (("evidence.npy", self.ev_positions), ("targets.npy", self.tgt_positions)):
            if (self.staging / name).stat().st_size != positions * self.hidden * 4:
                raise CacheError(f"{name} size does not match the index")
        save(self.staging / "index.json", {
            "hidden": self.hidden, "examples": len(self.rows),
            "evidence_positions": self.ev_positions,
            "target_positions": self.tgt_positions, "rows": self.rows,
        })
        manifest = {
            "identity": self.identity, "examples": len(self.rows),
            "evidence_positions": self.ev_positions, "target_positions": self.tgt_positions,
            "hidden": self.hidden,
            "files": {
                name: {"bytes": (self.staging / name).stat().st_size,
                       "sha256": _sha256(self.staging / name)}
                for name in ("evidence.npy", "targets.npy", "index.json")
            },
        }
        save(self.staging / "manifest.json", manifest)
        (self.staging / "progress.json").unlink()
        os.rename(self.staging, self.final)
        pointer = self.root / "CURRENT.json"
        tmp = self.root / f".CURRENT-{os.getpid()}.json"
        save(tmp, {"generation": self.final.name, "manifest_sha256": _sha256(self.final / "manifest.json")})
        os.replace(tmp, pointer)
        return manifest


class _Unbuffered:
    """Slice-able float32 rows read straight from disk, bypassing the buffer cache."""

    def __init__(self, path, hidden):
        import fcntl
        import os

        self.fd = os.open(path, os.O_RDONLY)
        try:
            fcntl.fcntl(self.fd, fcntl.F_NOCACHE, 1)
        except OSError:
            pass
        self.hidden = hidden

    def __getitem__(self, span):
        import os

        rows = span.stop - span.start
        if rows <= 0:
            return np.zeros((0, self.hidden), np.float32)
        raw = os.pread(self.fd, rows * self.hidden * 4, span.start * self.hidden * 4)
        if len(raw) != rows * self.hidden * 4:
            raise CacheError("short read from a published feature payload")
        return np.frombuffer(raw, dtype=np.float32).reshape(rows, self.hidden)


class Cache:
    """Read-only access to a published feature generation."""

    def __init__(self, root, identity=None, verify_digest=False):
        root = Path(root)
        pointer = root / "CURRENT.json"
        if not pointer.is_file():
            raise CacheError(f"no published generation under {root}")
        current = read(pointer)
        self.directory = root / current["generation"]
        manifest = read(self.directory / "manifest.json")
        if _sha256(self.directory / "manifest.json") != current["manifest_sha256"]:
            raise CacheError("manifest does not match CURRENT")
        if identity is not None and manifest["identity"] != identity:
            diff = sorted(k for k in set(identity) | set(manifest["identity"])
                          if identity.get(k) != manifest["identity"].get(k))
            raise CacheError(f"stale or mismatched cache; differing identity fields: {diff}")
        body = read(self.directory / "index.json")
        for name, info in manifest["files"].items():
            path = self.directory / name
            if path.stat().st_size != info["bytes"]:
                raise CacheError(f"{name} size changed since publication")
            if verify_digest and _sha256(path) != info["sha256"]:
                raise CacheError(f"{name} digest changed since publication")
        self.manifest = manifest
        self.hidden = body["hidden"]
        self.rows = body["rows"]
        self.by_key = {row["key"]: row for row in self.rows}
        if len(self.by_key) != len(self.rows):
            raise CacheError("duplicate keys in a published index")
        # Rows are read with pread under F_NOCACHE: a multi-GB read-only payload must not
        # grow the unified buffer cache and push the machine into memory pressure.
        self.evidence = _Unbuffered(self.directory / "evidence.npy", self.hidden)
        self.targets = _Unbuffered(self.directory / "targets.npy", self.hidden)
        self.meta = {k: v for k, v in body.items() if k != "rows"}

    def __len__(self):
        return len(self.rows)

    def batch(self, keys):
        """Padded batch. ``lengths`` has shape (B,): each row's true answer length."""
        rows = [self.by_key[key] for key in keys]
        width = max(row["ev_len"] for row in rows)
        depth = max(max(row["tgt_len"] for row in rows), 1)
        evidence = np.zeros((len(rows), width, self.hidden), dtype=np.float32)
        mask = np.zeros((len(rows), width), dtype=bool)
        target = np.zeros((len(rows), depth, self.hidden), dtype=np.float32)
        labels = np.zeros((len(rows), depth), dtype=np.int32)
        lengths = np.zeros((len(rows),), dtype=np.int32)
        for i, row in enumerate(rows):
            n = row["ev_len"]
            evidence[i, :n] = self.evidence[row["ev_start"] : row["ev_start"] + n]
            mask[i, :n] = True
            m = row["tgt_len"]
            if m:
                target[i, :m] = self.targets[row["tgt_start"] : row["tgt_start"] + m]
                labels[i, :m] = row["answer_ids"][:m]
            lengths[i] = m
        return {
            "keys": list(keys), "rows": rows,
            "evidence": mx.array(evidence), "mask": mx.array(mask),
            "target": mx.array(target), "labels": mx.array(labels),
            "lengths": lengths,
        }


def network_identity(frozen, path=None):
    from loopqwen.io import digest
    from loopqwen.ordinary_model import CERTIFIED_INVENTORY
    from loopqwen.v3 import worlds

    body = {
        "release": str(BASE),
        "revision": frozen.revision,
        "inventory": CERTIFIED_INVENTORY,
        "inventory_digest": digest(BASE / "tool-export-files.json"),
        "provenance_digest": digest(BASE / "provenance.json"),
        "weights_digest": digest(BASE / "model.safetensors"),
        "hidden_size": frozen.hidden_size,
        "tokenizer_digest": worlds.stable(
            {p.name: digest(p) for p in sorted(BASE.glob("tokenizer*"))
             + sorted(BASE.glob("vocab*")) + sorted(BASE.glob("merges*"))}
        ),
    }
    if path:
        save(path, body)
    return body
