"""Stream source- and length-balanced public preference pairs from immutable Parquet shards."""

import json
import random
import re
from collections import Counter, defaultdict

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
from mlx_lm.tokenizer_utils import load

from loopqwen.generate_cli import render
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_material import DATA, ROOT, fingerprint, lines
from scripts.generalist_panel import grams

REPO = "allenai/llama-3.1-tulu-3-8b-preference-mixture"
REV = "78a6f00785946cd24276c5dd075f83a143a3b1e6"
SOURCES = (
    "tulu-3-sft-reused-if",
    "tulu-3-sft-reused-on-policy-8b",
    "tulu-3-sft-reused-off-policy-8b",
    "tulu-3-persona-if",
)
CAP = 288


def build():
    tok = load(local_snapshot())
    held = set()
    known = {
        r["prompt_hash"]
        for f in ("training", "distill")
        for r in lines(DATA / (f + ".jsonl"))
    }
    for split in ("development", "confirmation", "transfer", "field"):
        for r in read(DATA / (split + ".json")):
            held.update(grams(r["prompt_ids"], 8))
            known.add(fingerprint(r["prompt"]))
    meta = HfApi().dataset_info(REPO, revision=REV, files_metadata=True)
    files = [s for s in meta.siblings if s.rfilename.endswith(".parquet")]
    fs = HfFileSystem()
    enrolled = defaultdict(list)
    counts = Counter()
    # The publisher stores several sources contiguously. Sample row groups across
    # the four shards. A fixed per-source cap gives every source the same weight.
    groups = []
    for f in files:
        path = f"datasets/{REPO}@{REV}/{f.rfilename}"
        with fs.open(path, "rb", block_size=2**18) as fp:
            p = pq.ParquetFile(fp)
            for i in range(p.num_row_groups):
                groups.append((path, i))
    rng = random.Random(50317)
    rng.shuffle(groups)
    used_groups = []
    # Ensure that the rarer persona source (tail of the last shard) is visited early.
    groups.sort(
        key=lambda x: 0 if x[0].endswith("00003-of-00004.parquet") and x[1] >= 52 else 1
    )
    for path, i in groups:
        if len(enrolled) == 2 * len(SOURCES) and all(
            len(v) == CAP for v in enrolled.values()
        ):
            break
        with fs.open(path, "rb", block_size=2**20) as fp:
            p = pq.ParquetFile(fp)
            tags = set(p.read_row_group(i, columns=["source"])["source"].to_pylist())
            if not any(
                "allenai/" + s in tags
                and any(len(enrolled[s, j]) < CAP for j in (False, True))
                for s in SOURCES
            ):
                continue
            rs = p.read_row_group(i).to_pylist()
        used_groups.append([path.rsplit("/", 1)[1], i])
        rng.shuffle(rs)
        for r in rs:
            tag = r["source"].removeprefix("allenai/")
            if tag not in SOURCES or all(
                len(enrolled[tag, j]) == CAP for j in (False, True)
            ):
                continue
            good, bad = r["chosen"], r["rejected"]
            if (
                len(good) != 2
                or len(bad) != 2
                or good[0] != bad[0]
                or good[0]["role"] != "user"
                or good[1]["role"] != bad[1]["role"]
                or good[1]["role"] != "assistant"
            ):
                counts["history"] += 1
                continue
            request = good[0]["content"].strip()
            g, b = (t[1]["content"].strip() for t in (good, bad))
            key = fingerprint(request)
            if (
                key in known
                or not request
                or not g
                or not b
                or g == b
                or "<|" in request + g + b
            ):
                counts["duplicate_or_empty"] += 1
                continue
            if max(len(request), len(g), len(b)) > 4000:
                counts["character_limit"] += 1
                continue
            if re.search(
                r"\b(?:malware|exploit|ransomware|gunpowder|pathogen|bomb|missile|firearm|suicide|methamphetamine|erotic)\b",
                request,
                re.IGNORECASE,
            ):
                counts["outside_workload"] += 1
                continue
            p = tok.encode(render(tok, request, True)[0])
            answers = [tok.encode("</think>\n\n" + v + "<|im_end|>") for v in (g, b)]
            a, z = map(len, answers)
            longer = a > z
            if (
                a == z
                or len(enrolled[tag, longer]) == CAP
                or min(a, z) < 8
                or max(a, z) > 288
                or max(a, z) > 1.5 * min(a, z)
                or len(p) + max(a, z) > 800
            ):
                counts["length_or_stratum"] += 1
                continue
            if grams(p, 1) & held:
                counts["heldout_overlap"] += 1
                continue
            enrolled[tag, longer].append(
                {
                    "id": r["id"],
                    "source": tag,
                    "hash": key,
                    "p": p,
                    "chosen": answers[0],
                    "rejected": answers[1],
                }
            )
            known.add(key)
        print(len(used_groups), sum(map(len, enrolled.values())), flush=True)
    if len(enrolled) != 8 or min(map(len, enrolled.values())) < CAP:
        raise ValueError({str(k): len(v) for k, v in enrolled.items()})
    splits = {"train": [], "validation": []}
    for i in range(CAP):
        block = [enrolled[s, k][i] for s in SOURCES for k in (False, True)]
        rng.shuffle(block)
        splits["train" if i < 256 else "validation"].extend(block)
    receipts = {}
    for split, rows in splits.items():
        out = DATA / ("preferences-" + split + ".jsonl")
        tmp = out.with_suffix(".tmp")
        with tmp.open("w") as fp:
            for r in rows:
                fp.write(json.dumps(r, separators=(",", ":")) + "\n")
        tmp.replace(out)
        receipts[split] = {
            "rows": len(rows),
            "sha256": digest(out),
            "chosen_tokens": sum(len(r["chosen"]) for r in rows),
            "rejected_tokens": sum(len(r["rejected"]) for r in rows),
        }
    save(
        ROOT / "preference-data.json",
        {
            "repo": REPO,
            "revision": REV,
            "shards": {f.rfilename: f.lfs.sha256 for f in files},
            "row_groups": used_groups,
            "sources": SOURCES,
            "rejections": counts,
            "splits": receipts,
        },
    )
    print(receipts)


if __name__ == "__main__":
    build()
