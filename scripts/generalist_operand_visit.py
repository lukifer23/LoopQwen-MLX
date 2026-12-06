"""Measure serving with the extra attention visit removed from frozen weights."""

import argparse
import itertools
from collections import Counter

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import paired
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_operand_data import ARMS, FOLDER
from scripts.generalist_score import grade_batches, score

SPLIT = "operand-visit"
PIN = ROOT / (SPLIT + ".json")
PUBLIC = DATA / (SPLIT + ".json")
READERS = tuple(a + "-once" for a in ARMS if "-aligned-" in a)
PROTOCOL = "thinking-long"


def enroll():
    source = DATA / "development.json"
    rows = read(source)
    families = sorted({r["family"] for r in rows})
    groups = [rows[i : i + 8] for i in range(0, len(rows), 8)]
    counts = [
        [sum(r["family"] == f for r in group) for f in families] for group in groups
    ]
    # A radix greater than the whole sample size makes vector sums exact as integers.
    signatures = [sum(n * 64**i for i, n in enumerate(g)) for g in counts]
    target = sum(8 * 64**i for i in range(len(families)))
    chosen = next(
        ix
        for ix in itertools.combinations(range(len(groups)), 7)
        if sum(signatures[k] for k in ix) == target
    )
    subset = [r for i in chosen for r in groups[i]]
    if set(Counter(r["family"] for r in subset).values()) != {8}:
        raise ValueError("Unbalanced sample")
    save(PUBLIC, subset)
    save(
        PIN,
        {
            "design": digest(PIN.with_suffix(".md")),
            "source": digest(source),
            "sha256": digest(PUBLIC),
            "batch_offsets": [i * 8 for i in chosen],
            "readers": READERS,
        },
    )
    print(chosen)


def analyze(arm, observed=False):
    from scripts.generalist_evaluate import run

    if not observed:
        run(arm, SPLIT, 8, PROTOCOL)
        score(arm, SPLIT, 8, PROTOCOL)
    full = arm.removesuffix("-once")

    def records(split, a):
        rows = read(OUT / "scores" / split / PROTOCOL / "batch-8" / (a + ".json"))[
            "rows"
        ]
        return {r["id"]: r for r in rows}

    raw = OUT / "generation"
    files = sorted((raw / SPLIT / PROTOCOL / "batch-8" / arm).glob("*.json"))
    planned = read(PIN)["batch_offsets"]
    if not files or len(files) > len(planned):
        raise ValueError("Missing or unexpected visit batches")
    source = read(PUBLIC)
    expected = {r["id"]: r for r in source[: 8 * len(files)]}
    _, graded = grade_batches(expected, files)
    b = {r["id"]: r for r in graded}
    a = records("development", full)
    partial = len(files) != len(planned)
    n_unchanged = 0
    out = []
    old_total = new_total = 0.0
    for i, offset in enumerate(planned[: len(files)]):
        p = raw / "development" / PROTOCOL / "batch-8" / full / f"{offset:04d}.json"
        q = raw / SPLIT / PROTOCOL / "batch-8" / arm / f"{i * 8:04d}.json"
        before, after = read(p), read(q)
        if before["identity"]["quantization"] != after["identity"]["quantization"]:
            raise ValueError(q)
        for x, y in zip(before["rows"], after["rows"], strict=True):
            if (x["id"], x["prompt_tokens"]) != (y["id"], y["prompt_tokens"]):
                raise ValueError(q)
            same = x["ids"] == y["ids"]
            n_unchanged += same
            out.append(
                {
                    "id": x["id"],
                    "identical_tokens": same,
                    "full_correct": a[x["id"]]["primary"],
                    "once_correct": b[y["id"]]["primary"],
                    "full_capped": x["capped"],
                    "once_capped": y["capped"],
                }
            )
        old_total += before["batch_seconds"]
        new_total += after["batch_seconds"]
    keys = sorted(b)
    save(
        FOLDER / "visit" / (arm + ("-partial.json" if partial else ".json")),
        {
            "enrollment": digest(PIN),
            **({"planned": len(source), "observed": len(b)} if partial else {}),
            "rows": out,
            "identical_tokens": n_unchanged,
            "once_vs_full": paired(
                {k: b[k]["primary"] for k in keys}, {k: a[k]["primary"] for k in keys}
            ),
            "native_seconds": {"full": old_total, "once": new_total},
            "speedup": old_total / new_total,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("build", *READERS))
    cli.add_argument(
        "--observed",
        action="store_true",
        help="Grade the recorded prefix without running more inference.",
    )
    args = cli.parse_args()
    enroll() if args.phase == "build" else analyze(args.phase, args.observed)
