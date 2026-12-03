"""Reduced multi-hop reading with BM25, supplied passages and a missing-evidence control."""

import argparse
import re
import tempfile
from pathlib import Path
import pyarrow.parquet as pq
from loopqwen.io import read, save, digest
from loopqwen.procedure_cli import ingest
from loopqwen.procedure_retrieval import build, lookup
from scripts.middle_depth_budget import worker
from scripts.procedure_attempts import ROOT, OUT, BUDGET
from scripts.procedure_panel import Reader


def material():
    src = Path("data/research_external/hotpotqa/validation-00000-of-00001.parquet")
    cases = []
    for row in pq.ParquetFile(src).iter_batches(batch_size=128).__next__().to_pylist():
        if row["type"] != "bridge":
            continue
        context = row["context"]
        titles = context["title"]
        passages = [
            title + "\n" + " ".join(sentences).strip()
            for title, sentences in zip(titles, context["sentences"])
        ]
        facts = row["supporting_facts"]
        evidence = {t for t in facts["title"]}
        gold = row["answer"]
        hidden = [
            p
            for t, p in zip(titles, passages)
            if t not in evidence and gold.lower() not in p.lower()
        ]
        if not hidden or gold.lower() in row["question"].lower():
            continue
        cases.append(
            dict(
                id=row["id"],
                question=row["question"],
                gold=gold,
                titles=titles,
                passages=passages,
                evidence=sorted(evidence),
                missing=hidden,
            )
        )
        if len(cases) == 8:
            break
    if len(cases) != 8:
        raise ValueError("incomplete bridge panel")
    save(
        ROOT / "hotpot.json",
        dict(
            source=digest(src),
            split="validation",
            license="research/licenses/HOTPOTQA-NOTICE.txt",
            cases=cases,
        ),
    )


def normalize(x):
    return " ".join(
        re.sub(r"\b(a|an|the)\b", " ", re.sub(r"[^\w\s]", "", x.lower())).split()
    )


def evaluate(arm):
    with worker("procedure", "reading-" + arm, root=OUT, budgets=BUDGET) as guard:
        reader = Reader(arm)
        results = []
        for case in read(ROOT / "hotpot.json")["cases"]:
            with tempfile.TemporaryDirectory() as tmp:
                store = Path(tmp)
                src = store / "source"
                src.write_text("\n\n".join(case["passages"]))
                rev = ingest(store, src)
                index, build_sec = build(store, rev["revision"])
                hit = lookup(index, rev["revision"], case["question"])
                for mode, passages in [
                    ("bm25", [h["text"] for h in hit]),
                    (
                        "support",
                        [
                            p
                            for t, p in zip(case["titles"], case["passages"])
                            if t in case["evidence"]
                        ],
                    ),
                    ("missing", case["missing"][:2]),
                ]:
                    prompt = (
                        "Use only these passages. Answer unknown if the evidence is insufficient. Give a short answer.\n"
                        + "\n".join(passages)
                        + "\n"
                        + case["question"]
                    )
                    pred = reader.decode(prompt, "thinking", 192, guard)
                    gold = "unknown" if mode == "missing" else case["gold"]
                    results.append(
                        dict(
                            id=case["id"],
                            mode=mode,
                            source_gold=case["gold"],
                            gold=gold,
                            retrieved_tokens=len(
                                reader.tok.encode("\n".join(passages))
                            ),
                            index_bytes=index.stat().st_size,
                            index_build_seconds=build_sec,
                            correct=normalize(pred["delivered"]) == normalize(gold),
                            **pred,
                        )
                    )
        save(
            OUT / "reading" / (arm + ".json"),
            dict(identity=reader.identity, rows=results),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("material", "evaluate"))
    p.add_argument("--arm", default="base")
    a = p.parse_args()
    material() if a.action == "material" else evaluate(a.arm)
