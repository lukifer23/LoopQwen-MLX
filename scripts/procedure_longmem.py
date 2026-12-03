"""Reduced LongMemEval oracle-history update and abstention panel with a lexical comparator."""

import argparse
from pathlib import Path
import re
import tempfile
import time
from urllib.request import urlopen
from loopqwen.io import digest, read, save
from loopqwen.procedure_cli import ingest
from loopqwen.procedure_retrieval import build, lookup
from scripts.procedure_panel import Reader
from scripts.procedure_attempts import ROOT, OUT, BUDGET
from scripts.middle_depth_budget import worker

SRC = Path("data/research_external/longmemeval/oracle.json")
URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_oracle.json"
SHA = "821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c"


def cases():
    if not SRC.exists():
        SRC.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=SRC.parent) as tmp:
            p = Path(tmp) / "oracle.json"
            with urlopen(URL, timeout=60) as resp:
                p.write_bytes(resp.read())
            if digest(p) != SHA:
                raise ValueError("upstream LongMemEval digest")
            p.rename(SRC)
    if digest(SRC) != SHA:
        raise ValueError("local LongMemEval digest")
    data = read(SRC)
    updates = [
        r
        for r in data
        if r["question_type"] == "knowledge-update"
        and not r["question_id"].endswith("_abs")
        and len(str(r["answer"]).split()) <= 3
    ][:4]
    abstentions = [r for r in data if r["question_id"].endswith("_abs")][:4]
    return updates + abstentions


def normalize(text):
    text = re.sub(r"[^a-z0-9 ]", "", str(text).strip().lower())
    return {"four": "4"}.get(text, text.removeprefix("the "))


def run(arm, guard):
    reader = Reader(arm)
    result = []
    for row in cases():
        turns = [
            f"{date} {t['role']}: {t['content']}"
            for date, s in zip(
                row["haystack_dates"], row["haystack_sessions"], strict=True
            )
            for t in s
        ]
        question = row["question"]
        doc = "\n\n".join(turns)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "history.txt"
            source.write_text(doc)
            revision = ingest(root, source)["revision"]
            index, tbuild = build(root, revision)
            start = time.perf_counter()
            hits = lookup(index, revision, question, limit=8)
            dt = time.perf_counter() - start
            for mode, history in (
                ("oracle-sessions", doc),
                ("bm25-8", "\n".join(r["text"] for r in hits)),
            ):
                ids = reader.tok.encode(history)
                limit = 4096
                history = reader.tok.decode(ids[-limit:])
                prompt = (
                    "Answer briefly from the dated history. If the answer is missing reply unknown.\n"
                    + history
                    + "\n"
                    + row["question_date"]
                    + " "
                    + question
                    + "\nAnswer:"
                )
                pred = reader.decode(prompt, "completion", 32, guard)
                is_abs = row["question_id"].endswith("_abs")
                target = "unknown" if is_abs else row["answer"]
                result.append(
                    dict(
                        id=row["question_id"],
                        mode=mode,
                        abstention=is_abs,
                        question=question,
                        gold=target,
                        original_history_tokens=len(ids),
                        used_history_tokens=min(len(ids), limit),
                        index_bytes=index.stat().st_size,
                        build_seconds=tbuild,
                        retrieval_seconds=dt,
                        correct=normalize(pred["delivered"]) == normalize(target),
                        **pred,
                    )
                )
    save(
        OUT / "longmem" / (arm + ".json"),
        dict(identity=reader.identity, source=SHA, rows=result),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("cohort", "evaluate"))
    p.add_argument("--arm", default="base")
    a = p.parse_args()
    if a.action == "cohort":
        save(
            ROOT / "longmem.json",
            dict(
                url=URL,
                sha256=SHA,
                ids=[r["question_id"] for r in cases()],
                license="MIT",
                design="First four update responses of at most three words and first four abstention IDs from the released oracle-history file. Native greedy completion, 32-token cap, last 4096 history tokens. Compare all provided oracle sessions and BM25 eight paragraphs. Strict short answer with explicit unknown, no official judge.",
            ),
        )
    else:
        with worker("procedure", "longmem-" + a.arm, root=OUT, budgets=BUDGET) as guard:
            run(a.arm, guard)
