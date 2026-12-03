"""Publish verified optimizer-generation deltas as independently writable portable files."""

import os
import stat
import tempfile
from pathlib import Path
from loopqwen.io import digest, read, save
from loopqwen.store import clone_or_copy


def publish_delta(source, target, state, manifest):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        staged = Path(scratch) / target.name
        clone_or_copy(source, staged)
        staged.chmod(staged.stat().st_mode | stat.S_IWUSR)
        sha = digest(staged)
        if sha != digest(source):
            raise OSError("staged delta differs from generation")
        metadata = dict(**state, sha256=sha, manifest=manifest)
        sidecar = staged.with_suffix(".json")
        save(sidecar, metadata)
        os.replace(staged, target)
        os.replace(sidecar, target.with_suffix(".json"))
    return metadata


def publish_rule_generation(
    store, generation, target, *, minimum_seconds=0, extra=None
):
    with tempfile.TemporaryDirectory() as scratch:
        original = Path(scratch) / "generation"
        store.materialize(generation["manifest"], original)
        state = read(original / "state.json")
        if state["step"] != generation["step"] or state["seconds"] < minimum_seconds:
            raise ValueError("rule generation does not satisfy the selected horizon")
        return publish_delta(
            original / "adapter.safetensors",
            target,
            dict(**state, **(extra or {})),
            generation["manifest"],
        )
