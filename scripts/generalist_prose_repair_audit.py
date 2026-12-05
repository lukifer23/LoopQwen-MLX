"""Verify actual repair exposure, book targets and overlapping earlier prose supervision."""

from collections import Counter, defaultdict
from pathlib import Path

from mlx_lm.tokenizer_utils import load

from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_delivery_fit import positions
from scripts.generalist_material import DATA, OUT, lines
from scripts.generalist_prose_repair import DATASET, FOLDER, PIN, TAG


def main():
    pin, rows = read(PIN), read(DATASET)
    if digest(DATASET) != pin["training"]:
        raise ValueError("Different repair examples")
    tok = load(local_snapshot())
    books = {}
    for name, sha in pin["books"].items():
        path = Path(name)
        if digest(path) != sha:
            raise ValueError(path)
        books[path.stem] = path.read_text()
    windows = defaultdict(set)
    samples = defaultdict(Counter)
    for start in range(0, len(rows), 64):
        pack = read(FOLDER / "fit" / f"{TAG}-{start + 64}.json")
        if pack["identity"]["enrollment"] != digest(PIN):
            raise ValueError("Different optimizer enrollment")
        for i, (row, step) in enumerate(
            zip(rows[start : start + 64], pack["records"], strict=True), start + 1
        ):
            family = row["family"]
            expected = (
                i,
                row["source"],
                family,
                len(positions(row)),
                len(row["compact"]) + len(row["a"]) - 1,
            )
            if (
                tuple(
                    step[k] for k in ("step", "source", "family", "targets", "shifted")
                )
                != expected
            ):
                raise ValueError(i)
            samples[family].update(
                updates=1,
                targets=step["targets"],
                shifted=step["shifted"],
                seconds=step["seconds"],
            )
            if family != "raw-book":
                continue
            offset = row["offset"]
            sequence = tok.encode(books[row["source"]][offset : offset + 3000])
            if sequence[:160] != row["compact"] + row["a"]:
                raise ValueError("Raw target differs from source")
            for j in range(33):
                windows[tuple(row["a"][j : j + 32])].add((row["source"], offset))
    prior_hits = {}
    seen_passages = set()
    for file in (
        "training.jsonl",
        "distill.jsonl",
        "trajectory.jsonl",
        "filing-context-fit.jsonl",
    ):
        hits = set()
        path = DATA / file
        for row in lines(path):
            if row["family"] not in {"prose", "language-retention", "prose-rehearsal"}:
                continue
            text = row.get("compact", row.get("p", [])) + row["a"]
            for j in range(len(text) - 31):
                hits.update(windows.get(tuple(text[j : j + 32]), ()))
        prior_hits[file] = {
            "sha256": digest(path),
            "passages_with_32_token_overlap": len(hits),
        }
        seen_passages.update(hits)
    charges = [
        r
        for p in (OUT / "charges").glob("*.json")
        if (r := read(p)).get("budget_group") == "generalist-prose-repair-fit"
    ]
    if not charges or any(r["status"] == "running" for r in charges):
        raise ValueError("Missing complete native fit charges")
    save(
        FOLDER / "exposure.json",
        {
            "training": digest(PIN),
            "sources": len(books),
            "sampled_targets": sum(v["targets"] for v in samples.values()),
            "logged_updates": sum(v["updates"] for v in samples.values()),
            "families": samples,
            "prose_target_overlap": prior_hits,
            "passages_with_any_prior_32_token_overlap": len(seen_passages),
            "worker_seconds": sum(r["seconds"] for r in charges),
            "peak_mlx": max(r["final"]["peak"] for r in charges),
        },
    )


if __name__ == "__main__":
    main()
