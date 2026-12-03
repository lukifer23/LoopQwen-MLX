"""Enroll complete authored responses and both sides of three real evidence contrasts."""

import gzip
import json
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from mlx_lm.tokenizer_utils import load

from loopqwen.identity import fingerprint as record_digest
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from loopqwen.research.native_function_data import token_pair
from scripts.generalist_material import DATA, EXT, ROOT, fingerprint, lines
from scripts.generalist_panel import grams

DESIGN = ROOT / "grounded-delivery.md"
PIN = ROOT / "grounded-delivery.json"
TRAIN = DATA / "grounded-delivery.jsonl"
SOURCE = Path("research/sources/contrastive-worlds")
HUMAN = Path("research/sources/human-assistance/originals.json")
PAIR_FAMILIES = ("full_rows", "qualitative", "service_reply")
REHEARSAL = ("worked-arithmetic", "report-arithmetic", "grounded-reading", "inference")


def build():
    rng = random.Random(419079)
    tok = load(local_snapshot())
    cohort = SOURCE / "training.json.gz"
    dolly = EXT / "dolly/original.jsonl"
    sources = {
        cohort: read(SOURCE / "qualification.json")["training"],
        dolly: read(ROOT / "upstream-inputs.json")[str(dolly)]["sha256"],
        DATA / "trajectory.jsonl": read(ROOT / "trajectory-data.json")["sha256"],
        HUMAN: "d78f896fae9e0967523e776e3aa735640264a1eaa6d0fe038fb708e6d0700000",
    }
    for source, sha in sources.items():
        if digest(source) != sha:
            raise ValueError(source)
    held_spans, held_text = set(), set()
    for split in ("development", "confirmation", "transfer", "field"):
        for row in read(DATA / (split + ".json")):
            held_text.add(fingerprint(row["prompt"]))
            held_spans.update(grams(tok.encode(row["prompt"]), 8))
    seen = {
        r["prompt_hash"]
        for file in ("training", "distill", "trajectory")
        for r in lines(DATA / (file + ".jsonl"))
    }
    seen.update(
        r["hash"]
        for file in ("preferences-train", "preferences-validation")
        for r in lines(DATA / (file + ".jsonl"))
    )
    seen.update(held_text)
    rejected = Counter()
    groups = defaultdict(list)

    def overlaps(text):
        return fingerprint(text) in held_text or bool(
            grams(tok.encode(text), 1) & held_spans
        )

    def authored(tag, key, question, answer):
        if len(groups[tag]) >= 128:
            return
        question, answer = question.strip(), answer.strip()
        ph = fingerprint(question)
        if (
            not answer
            or not question
            or ph in seen
            or overlaps(question)
            or overlaps(answer)
        ):
            rejected[tag + "/duplicate-or-held"] += 1
            return
        if any(s in question + answer for s in ("<|im_", "<think>", "</think>")):
            rejected[tag + "/embedded-control"] += 1
            return
        p, a = token_pair(
            tok,
            {
                "messages": [{"role": "user", "content": question}],
                "tools": [],
                "target": {"role": "assistant", "content": answer},
            },
        )
        if len(a) > 768 or len(p) + len(a) > 1536 or len(answer.split()) < 15:
            rejected[tag + "/length"] += 1
            return
        seen.add(ph)
        groups[tag].append({"family": tag, "source": str(key), "p": p, "a": a})

    published = list(lines(dolly))
    rng.shuffle(published)
    for record in published:
        category = record["category"]
        tag = {
            "creative_writing": "creative",
            "brainstorming": "ideas-or-summary",
            "summarization": "ideas-or-summary",
            "open_qa": "human-answer",
            "general_qa": "human-answer",
        }.get(category)
        if tag:
            prompt = record["instruction"] + (
                "\n\n" + record["context"] if record["context"] else ""
            )
            authored(
                tag, record_digest(record), prompt, record["response"]
            )
    volunteers = read(HUMAN)["splits"]["train"]["selected"]
    for r in sorted(volunteers, key=lambda r: fingerprint("delivery/" + r["tree"])):
        authored("assistance", r["tree"], r["question"], r["answer"])

    trajectories = list(lines(DATA / "trajectory.jsonl"))
    rng.shuffle(trajectories)
    for r in trajectories:
        tag = r["family"]
        if tag not in (*REHEARSAL, "prose-rehearsal") or len(groups[tag]) >= (
            256 if tag == "prose-rehearsal" else 128
        ):
            continue
        groups[tag].append(
            {
                "family": tag,
                "source": r["source_id"],
                "window": r["prompt_hash"],
                "p": r["p"],
                "a": r["a"],
            }
        )

    pairs = defaultdict(list)
    with gzip.open(cohort, "rt") as stream:
        for r in json.load(stream):
            if r["group"] in PAIR_FAMILIES:
                pairs[r["group"], r["pair"]].append(r)
    keys = sorted(pairs)
    rng.shuffle(keys)
    for tag, key in keys:
        if len(groups[tag]) >= 128:
            continue
        members = sorted(pairs[tag, key], key=lambda r: r["member"])
        if [r["member"] for r in members] != [0, 1]:
            raise ValueError(key)
        rendered = []
        for i, r in enumerate(members):
            other = members[1 - i]["target"]
            if r["rejected"][0]["target"] != other:
                raise ValueError("Alternative is not the other published answer")
            if any(
                overlaps(m["content"])
                for m in [*r["messages"], r["target"]]
                if m.get("content")
            ):
                rejected[tag + "/held"] += 1
                break
            p, a = token_pair(tok, r)
            q, alt = token_pair(tok, {**r, "target": other})
            if p != q or a == alt:
                raise ValueError("Answer contrast did not retain its input")
            if len(p) + max(len(a), len(alt)) > 1536:
                rejected[tag + "/length"] += 1
                break
            difference = next(j for j, (x, y) in enumerate(zip(a, alt)) if x != y)
            rendered.append(
                {
                    "family": tag,
                    "source": key,
                    "member": i,
                    "p": p,
                    "a": a,
                    "difference": difference,
                    "other_token": alt[difference],
                }
            )
        if len(rendered) == 2:
            if rendered[0]["p"] == rendered[1]["p"] or any(
                r["other_token"] != rendered[1 - i]["a"][r["difference"]]
                for i, r in enumerate(rendered)
            ):
                raise ValueError("Hidden or inconsistent evidence fork")
            groups[tag].append(rendered)
    rows = []
    for cycle in range(128):
        batch = [
            groups[tag][cycle]
            for tag in (
                "creative",
                "ideas-or-summary",
                "assistance",
                "human-answer",
                *REHEARSAL,
            )
        ]
        batch.extend(groups["prose-rehearsal"][cycle * 2 : cycle * 2 + 2])
        for tag in PAIR_FAMILIES:
            batch.extend(groups[tag][cycle])
        rng.shuffle(batch)
        rows.extend(batch)
    identities = {
        (r["family"], r["source"], r.get("member"), r.get("window")) for r in rows
    }
    if len(rows) != 2048 or len(identities) != len(rows):
        raise ValueError("Incomplete or repeated training rows")
    with tempfile.NamedTemporaryFile(mode="w", dir=DATA, delete=False) as output:
        for r in rows:
            output.write(json.dumps(r, separators=(",", ":")) + "\n")
    Path(output.name).replace(TRAIN)
    count = {}
    for tag in groups:
        sr = [r for r in rows if r["family"] == tag]
        lens = [len(r["p"]) + len(r["a"]) - 1 for r in sr]
        count[tag] = {
            "rows": len(sr),
            "source_ids": len({r["source"] for r in sr}),
            "sequence_tokens": sum(lens),
            "response_tokens": sum(len(r["a"]) for r in sr),
            "sequence_p50_p95_max": [
                float(v) for v in np.quantile(lens, [0.5, 0.95, 1])
            ],
        }
    save(
        PIN,
        {
            "design": digest(DESIGN),
            "sha256": digest(TRAIN),
            "bytes": TRAIN.stat().st_size,
            "sources": {str(p): sha for p, sha in sources.items()},
            "families": count,
            "rejected": rejected,
            "historical_prompt_grams": len(held_spans),
        },
    )
    print(digest(TRAIN), len(rows), sum(r["sequence_tokens"] for r in count.values()))


if __name__ == "__main__":
    build()
