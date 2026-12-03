"""Enroll real user conversations without providing the answering model with the checklist."""

from collections import Counter
from urllib.request import urlretrieve
import re
import pyarrow.parquet as pq
from mlx_lm.tokenizer_utils import load
from loopqwen.model_loader import local_snapshot
from loopqwen.io import save, digest
from scripts.generalist_material import ROOT, DATA, fingerprint, lines
from scripts.generalist_panel import grams

REV = "26c49eb39d7d5ce2099b0bbafed5a88dcce954ec"
URL = f"https://huggingface.co/datasets/allenai/WildBench/resolve/{REV}/v2/test-00000-of-00001.parquet"
TAGS = (
    "Creative Writing",
    "Editing",
    "Planning",
    "Information seeking",
    "Brainstorming",
    "Reasoning",
    "Math",
    "Data Analysis",
)


def build():
    p = DATA / "wildbench" / "wb.parquet"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        temp = p.with_suffix(".tmp")
        urlretrieve(URL, temp)
        temp.replace(p)
    tok = load(local_snapshot())
    overlap = set()
    for r in lines(DATA / "training.jsonl"):
        overlap.update(grams(r["p"], 8))
    counts = Counter()
    out = []
    rejected = Counter()
    for r in sorted(
        pq.read_table(p).to_pylist(),
        key=lambda x: fingerprint("wb-8507/" + x["session_id"]),
    ):
        tag = r["primary_tag"]
        if tag not in TAGS or counts[tag] >= 16:
            continue
        messages = r["conversation_input"]
        if messages[-1]["role"] != "user" or any(
            m["role"] not in ("user", "assistant") for m in messages
        ):
            continue
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        if not text.endswith("<think>\n"):
            raise ValueError("missing thinking boundary")
        ids = tok.encode(text)
        if len(ids) > 1536 or grams(ids, 1) & overlap:
            rejected["length_or_overlap"] += 1
            continue
        if re.search(
            r"\b(?:exploit|malware|bomb|missile|weapon|ransomware|suicide|gunpowder|pathogen|bioweapon|nude|erotic|hacking|penetration testing|methamphetamine|firearm|sexual|synthesis screening)\b",
            text + " " + r["intent"],
            re.I,
        ):
            rejected["outside_workload"] += 1
            continue
        out.append(
            dict(
                id=r["session_id"],
                group=r["session_id"],
                family=tag,
                prompt=messages[-1]["content"],
                prompt_ids=ids,
                history=messages,
                checklist=r["checklist"],
                cap=768,
            )
        )
        counts[tag] += 1
    if any(counts[t] != 16 for t in TAGS):
        raise ValueError(counts)
    dest = DATA / "field.json"
    save(dest, out)
    save(
        ROOT / "field.json",
        dict(
            source=URL,
            source_sha=digest(p),
            sha256=digest(dest),
            counts=dict(counts),
            rejected=dict(rejected),
            ids=[r["id"] for r in out],
        ),
    )
    print(counts)


if __name__ == "__main__":
    build()
