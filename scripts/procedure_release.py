"""Publish verified optimizer-generation deltas as independently writable portable files."""

import os
import shutil
import tempfile
from pathlib import Path
from loopqwen.io import digest, read, save


def publish_delta(source, target, state, manifest):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        staged = Path(scratch) / target.name
        shutil.copyfile(source, staged)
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
