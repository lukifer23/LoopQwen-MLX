"""Verify the target tokens actually consumed by every mixed-stream update."""

from collections import defaultdict
import json
from pathlib import Path
import re
import sqlite3
import time
from tokenizers import Tokenizer
from loopqwen.io import read, save, digest
from loopqwen.data.procedure import execute
from loopqwen.procedure_cli import policy
from scripts.procedure_layout import ROOT, OUT


def audit():
    source = ROOT / "conversion-training.json"
    tokenizer = Tokenizer.from_file("exports/standalone-middle-576/base/tokenizer.json")
    books = {
        r["id"]: r
        for r in read("research/data/source-balanced-training.json")["rows"]
        if r["source"].startswith("PG19/train/")
    }
    math_file = Path("data/research_external/gsm-train.jsonl")
    gsm = {
        r["question"]: r["answer"].split("#### ")[-1].strip()
        for r in map(json.loads, math_file.read_text().splitlines())
    }
    data = defaultdict(list)
    for row in read(source):
        start = time.perf_counter()
        key = row["family"]
        p = tokenizer.decode(row["p"])
        gold = tokenizer.decode(row["a"]).strip()
        if key == "ordinary-prose":
            book = books[row["id"]]
            ok = (
                book["ids"][:96] == row["p"] + row["a"]
                and book["source"] == row["source"]
            )
        elif key == "gsm8k-train":
            ok = gsm[p.removesuffix("\nFinal answer:")] == gold
        elif key == "publication":
            team = re.search(r"Which dossier serves the (\w+) team", p)[1]
            place = re.search(rf"The {team} team uses the ([^.]+)\.", p)[1]
            target = re.search(
                rf"The dossier at the {re.escape(place)} is (V\d+)\.", p
            )[1]
            ok = target == gold
        elif key == "sqlite":
            statements = p.splitlines()[:-1]
            with sqlite3.connect(":memory:") as db:
                for statement in statements:
                    cursor = db.execute(statement)
                ok = str(cursor.fetchone()[0]) == gold
        elif key == "dials":
            doc, q, _ = p.rsplit("\n", 2)
            name = re.search(r"Where does (\w+) finish|final setting of (\w+)", q)
            ok = execute(doc + "\n").get(name[1] or name[2], "unknown") == gold
        else:
            doc, q, _ = p.rsplit("\n", 2)
            ok = policy(doc, q.removesuffix(". Decision?"))["action"] == gold
        if not ok:
            raise ValueError((key, row["id"]))
        data[key].append(
            dict(
                id=row["id"],
                source=row.get("source", row["id"]),
                prompt=len(row["p"]),
                targets=len(row["a"]),
                seconds=time.perf_counter() - start,
            )
        )
    save(
        OUT / "corpus-audit.json",
        dict(
            training_sha=digest(source),
            sampled_teacher_generations=0,
            by_family={
                k: dict(
                    verified=len(v),
                    unique_examples=len({r["id"] for r in v}),
                    unique_sources=len({r["source"] for r in v}),
                    target_tokens=sum(x["targets"] for x in v),
                    recheck_seconds=sum(x["seconds"] for x in v),
                    rows=v,
                )
                for k, v in data.items()
            },
        ),
    )


if __name__ == "__main__":
    audit()
