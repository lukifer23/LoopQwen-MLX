"""Restore the locked repair checkpoint from the store and prove it serves.

Materialises the manifest by digest, checks every file hash against the manifest,
loads the repaired decoder through the ordinary constructor, and produces one greedy
answer. This is the restore path a later reader runs.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

from loopqwen.io import digest, save
from loopqwen.ordinary_model import ordinary
from loopqwen.store import Store, load_config
from loopqwen.v21 import install
from scripts.loopqwen_v21_common import MODELS, REPORT, SEED
from scripts.loopqwen_v21_repair_diagnose import generate_plain

OUT = REPORT / "repair"
PROMPT = "A shop has 35 bolts and sells 18. How many bolts remain? Answer briefly."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", help="Manifest to restore; defaults to pins/repair-child")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    config = load_config()
    store = Store(config["root"], config)
    manifest = args.generation or (store.get_ref("pins/repair-child") or {}).get("manifest")
    if not manifest:
        raise SystemExit("No repair pin and no --generation")
    destination = Path("outputs") / "repair-restore" / manifest[:16]
    if destination.exists():
        import shutil

        shutil.rmtree(destination)
    receipt = store.materialize(manifest, destination)
    body = store.read_manifest(manifest)
    mismatches = [
        name
        for name, sha in body["files"].items()
        if digest(destination / name) != sha
    ]
    state = json.loads((destination / "state.json").read_text())
    store.close()

    base, tok, _ = ordinary(MODELS / "base", require_release=True)
    model = install(base.text, passes=3, seed=SEED, readout=False)
    weights = mx.load(str(destination / "adapters.safetensors"))
    expected = dict(tree_flatten(model.trainable_parameters()))
    if weights.keys() != expected.keys():
        raise SystemExit("Restored tensor inventory differs from the repaired decoder")
    model.load_weights(list(weights.items()), strict=False)
    model.eval()
    prompt_ids = tok.encode(
        tok.apply_chat_template(
            [{"role": "user", "content": PROMPT}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        ),
        add_special_tokens=False,
    )
    tokens = generate_plain(model, prompt_ids, max_tokens=48)
    answer = tok.decode(tokens)
    receipt = {
        "manifest": manifest,
        "step": state.get("step"),
        "positions": state.get("positions"),
        "lineage": state.get("lineage"),
        "parent": body["meta"].get("parent"),
        "directory": str(destination),
        "files": len(body["files"]),
        "mismatches": mismatches,
        "load": "ok" if not mismatches else "failed",
        "passes": 3,
        "prompt": PROMPT,
        "answer": answer,
        "answer_tokens": tokens,
        "seconds": time.monotonic() - started,
        "peak_bytes": mx.get_peak_memory(),
        "restore_command": (
            ".venv/bin/python -m scripts.loopqwen_store materialize "
            + manifest
            + " <destination>"
        ),
    }
    save(OUT / "restore.json", receipt)
    print(json.dumps(receipt, indent=1))
    if mismatches:
        raise SystemExit("Restored content does not match the manifest")


if __name__ == "__main__":
    main()
