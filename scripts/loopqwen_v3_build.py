"""M1: build the frozen v3 corpus and the staged, restart-safe feature cache.

Corpus generation is CPU side and deterministic. The only GPU work is the frozen Base
prefill that fills the evidence cache, run in length-sorted batches. The cache is
written into a staging generation and published only after a completeness, key,
size, digest and identity check. Re-running resumes the staging generation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx

from loopqwen.io import save
from loopqwen.v3 import corpus, features, worlds
from scripts.loopqwen_v3_common import REPORT, RUN, charged

OUT = REPORT / "build"
CORPUS = RUN / "corpus"
FEATURES = RUN / "features"
BUILDER = "v3.1"


def train_rows(train):
    """(key, prompt, answer, meta) for every cache entry of the training pool."""
    out = []
    for row in train:
        base = {"family": row["family"], "row": row["id"], "steps": row["transitions"]}
        if row.get("split"):
            out.append((
                f"{row['id']}:pre", row["prefix_prompt"], "",
                {**base, "kind": "prefix", "pre_steps": row["split"]},
            ))
            out.append((
                f"{row['id']}:suf", row["suffix_prompt"], row["answer"],
                {**base, "kind": "suffix", "pre_steps": row["split"], "pre": f"{row['id']}:pre"},
            ))
        else:
            out.append((row["id"], row["prompt"], row["answer"], {**base, "kind": "full", "pre_steps": 0}))
    return out


def identity_for(frozen, manuscript):
    body = {
        "builder": BUILDER,
        "network": features.network_identity(frozen),
        "train_digest": manuscript["cohorts"]["train"]["digest"],
        "train_items": manuscript["cohorts"]["train"]["items"],
        "max_prompt": features.MAX_PROMPT,
        "max_answer": features.MAX_ANSWER,
        "hidden": frozen.hidden_size,
    }
    body["tag"] = worlds.stable(body)[:12]
    return body


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-family", type=int, default=2000)
    parser.add_argument("--dev-per-family", type=int, default=240)
    parser.add_argument("--locked-per-family", type=int, default=300)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--out", default=str(OUT / "result.json"))
    args = parser.parse_args()

    receipt = {"stage": "M1-full"}
    with charged("profile", "v3/build-full") as guard:
        started = time.monotonic()
        body = corpus.build(
            per_family=args.per_family, dev_per_family=args.dev_per_family,
            locked_per_family=args.locked_per_family,
        )
        manuscript = corpus.write(body, CORPUS)
        receipt["corpus"] = {"directory": str(CORPUS), "manuscript": manuscript,
                             "seconds": round(time.monotonic() - started, 2)}

        frozen = features.Frozen()
        receipt["device"] = frozen.device
        identity = identity_for(frozen, manuscript)
        receipt["identity"] = identity
        entries = train_rows(body["train"])
        writer = features.Writer(FEATURES, identity, [e[0] for e in entries], hidden=frozen.hidden_size)
        receipt["resumed_rows"] = len(writer.rows)
        done = writer.done()
        todo = [e for e in entries if e[0] not in done]
        extract = time.monotonic()
        for start in range(0, len(todo), args.chunk):
            chunk = todo[start : start + args.chunk]
            pairs = []
            for key, prompt, answer, _ in chunk:
                prompt_ids = frozen.tokenizer.encode(prompt)
                answer_ids = frozen.tokenizer.encode(answer) if answer else []
                if len(prompt_ids) > features.MAX_PROMPT or len(answer_ids) > features.MAX_ANSWER:
                    raise RuntimeError(f"length bound exceeded at {key}")
                if answer and frozen.tokenizer.encode(prompt + answer)[: len(prompt_ids)] != prompt_ids:
                    raise RuntimeError(f"token boundary is not a prefix at {key}")
                pairs.append((prompt_ids, answer_ids))
            for (key, _p, _a, meta), (prompt_ids, answer_ids), (ev, tg) in zip(
                chunk, pairs, frozen.examples(pairs, width=8)
            ):
                writer.add(key, ev, tg, answer_ids,
                           meta={**meta, "prompt_tokens": len(prompt_ids)})
            writer.checkpoint()
            guard()
        manifest = writer.publish()
        mx.synchronize()
        receipt["features"] = {
            "entries": len(entries), "extract_seconds": round(time.monotonic() - extract, 2),
            "directory": str(FEATURES), "manifest": manifest,
            "peak_memory_gib": round(mx.get_peak_memory() / 2**30, 3),
        }
        receipt["elapsed_seconds"] = round(time.monotonic() - started, 2)
        save(Path(args.out), receipt)
        print(json.dumps({
            "cohorts": {k: v["items"] for k, v in manuscript["cohorts"].items()},
            "audit": manuscript["audit"],
            "entries": len(entries),
            "extract_seconds": receipt["features"]["extract_seconds"],
            "bytes": {k: v["bytes"] for k, v in manifest["files"].items()},
        }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
