"""Reconstruct both parent and child rehearsal schedules from pinned sources in a fresh tree."""

import hashlib
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_delivery_fit import positions
from scripts.generalist_prose_repair import DATASET, PREVIOUS
from scripts.generalist_rehearsal_rebuild import scoring_tree
from scripts.generalist_technical_rehearsal import (
    DATA,
    EXT,
    FOLDER,
    MODES,
    PIN,
    PRIOR,
    ROOT,
    SOURCE,
    path,
)


def inventory(rows):
    return Counter(
        hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest() for r in rows
    )


def main():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    files = [Path(p) for p in read(PRIOR)["books"]]
    files.extend(EXT / "distillation-prose" / name for name in read(PIN)["sources"])
    files.extend((DATA / "retention.json", PREVIOUS))
    inputs = [
        Path("scripts"),
        Path("loopqwen"),
        Path("experiments"),
        Path("research/experiments"),
        ROOT,
        SOURCE,
    ]
    begin = time.monotonic()
    with scoring_tree(commit, inputs, files) as (clean, run):
        (clean / PRIOR).unlink()
        (clean / PIN).unlink()
        run("prose_repair", "build")
        run("technical_rehearsal", "build")
        checked = {
            p: digest(clean / p)
            for p in (DATASET, PRIOR, PIN, *(path(mode) for mode in MODES))
        }
        if any(digest(k) != v for k, v in checked.items()):
            raise ValueError("Reconstructed schedules or enrollment differ")
        books = read(clean / DATASET)
        mixed = read(clean / path("mixed-48109"))
        reordered = read(clean / path("book-59117"))
        reordered_mixed = read(clean / path("mixed-59117"))
        if inventory(books) != inventory(reordered) or inventory(mixed) != inventory(
            reordered_mixed
        ):
            raise ValueError("Training orders differ in exposure")
        for a, b in ((books, mixed), (reordered, reordered_mixed)):
            changes = Counter(
                (x["family"], y["family"]) for x, y in zip(a, b, strict=True) if x != y
            )
            if changes != {("raw-book", "raw-technical"): 128} or any(
                positions(x) != positions(y) for x, y in zip(a, b, strict=True)
            ):
                raise ValueError("Unmatched rows or supervised positions")
    save(
        FOLDER / "clean-inputs.json",
        {
            "commit": commit,
            "supplied": {str(p): digest(p) for p in files},
            "rebuilt": {str(p): v for p, v in checked.items()},
            "seconds": time.monotonic() - begin,
            "scope": "Regenerated G11 and both mixtures in both orders from the filing training stream, raw books, CPython chapters, registered retention passages and tokenizer. Checked identical target positions and all 384 surviving rows within each pair, plus identical exposure across optimizer orders.",
        },
    )


if __name__ == "__main__":
    main()
