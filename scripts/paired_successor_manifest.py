"""Expand the frozen A12 counter generator and validate every charged production update."""

import gzip
import hashlib
import json
from pathlib import Path
from loopqwen.export_runtime import load_export_tokenizer
from loopqwen.io import read, save
from loopqwen.v3.features import BASE
from scripts.paired_successor_data import ROOT, OUT, episode


def main():
    tok = load_export_tokenizer(
        BASE, eos_token_ids=[read(BASE / "config.json")["text_config"]["eos_token_id"]]
    )

    class Tokens:
        ids = staticmethod(tok.encode)

    path = ROOT / "training.jsonl.gz"
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        with (
            tmp.open("wb") as file,
            gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as f,
        ):
            for step in range(1, 5001):
                for i in range(4):
                    row, _ = episode(Tokens, step, i)
                    f.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
        tmp.replace(path)
    with gzip.open(path, "rt") as f:
        items = [json.loads(s) for s in f]
    assert len(items) == 20000
    result = {}
    for arm in ("mixed", "twin"):
        chunks = [read(f) for f in sorted((OUT / "train" / arm).glob("*.json"))]
        if not chunks:
            continue
        history = [u for c in chunks for u in c["updates"]]
        assert [r["step"] for r in history] == list(range(1, len(history) + 1))
        for r in history:
            expected = items[4 * (r["step"] - 1) : 4 * r["step"]]
            assert (
                r["episodes"] == [x["id"] for x in expected]
                and r["stage"] == expected[0]["stage"]
            )
        result[arm] = dict(
            verified_updates=len(history),
            episodes=4 * len(history),
            init=chunks[0]["init"],
        )
    if len(result) == 2:
        assert result["twin"]["init"] == result["mixed"]["init"]
    save(
        OUT / "manifest-audit.json",
        dict(enrollment=hashlib.sha256(path.read_bytes()).hexdigest(), arms=result),
    )


if __name__ == "__main__":
    main()
