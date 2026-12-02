"""Freeze no-exemplar recall worlds with token-level identities, independently of any fit."""

import hashlib
import json
import random
from pathlib import Path

from loopqwen.export_runtime import load_export_tokenizer
from loopqwen.io import read
from loopqwen.v3 import features, native

ROOT = Path("research/diagnostics/native-handoff")
PANEL = ROOT / "pairs.jsonl"


def identity(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def panel():
    tokenizer = load_export_tokenizer(
        features.BASE,
        eos_token_ids=[
            read(features.BASE / "config.json")["text_config"]["eos_token_id"]
        ],
    )
    for split, n, count in [
        ("development", 6, 2),
        ("confirmation", 6, 24),
        ("confirmation", 12, 12),
        ("confirmation", 24, 12),
        ("replication", 6, 12),
    ]:
        for index in range(count):
            rng = random.Random(f"writer-reader:20261202:{split}:{n}:{index}")
            world = native.recall_world(rng, n)
            q = index % n if n <= count else index * n // count + index % 2
            other = (q + 1 + rng.randrange(n - 1)) % n
            twin = [dict(unit) for unit in world]
            while twin[q]["code"] == world[q]["code"]:
                twin[q]["code"] = str(rng.randrange(1000, 10000))
            prefixes = [native.recall_prefix_pad(w) for w in (world, twin)]
            suffixes = [native.recall_suffix(world[j]["name"]) for j in (q, other)]
            row = {
                "split": split,
                "n": n,
                "q": q,
                "untouched": other,
                "prefixes": prefixes,
                "suffixes": suffixes,
                "prefix_ids": list(map(tokenizer.encode, prefixes)),
                "suffix_ids": list(map(tokenizer.encode, suffixes)),
                "gold": [world[q]["code"], twin[q]["code"]],
                "untouched_gold": world[other]["code"],
            }
            assert len(row["prefix_ids"][0]) == len(row["prefix_ids"][1])
            yield dict(id=f"{split}-{identity(row)}", **row)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    PANEL.write_text(
        "".join(json.dumps(x, separators=(",", ":")) + "\n" for x in panel())
    )
