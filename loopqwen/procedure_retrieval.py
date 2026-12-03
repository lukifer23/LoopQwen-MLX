"""SQLite FTS5 paragraph retrieval and a source-open reader over an immutable edition."""

import os
from pathlib import Path
import re
import sqlite3
import tempfile
import time
from .procedure_cli import artifact


def paragraphs(doc):
    for chunk in re.split(r"\n\s*\n", doc):
        words = chunk.split()
        for i in range(0, len(words), 96):
            yield " ".join(words[i : i + 96])


def build(store, revision):
    start = time.perf_counter()
    doc, _ = artifact(store, revision)
    path = store / (revision + ".fts5")
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=store) as tmp:
            scratch = Path(tmp) / "index"
            with sqlite3.connect(scratch) as db:
                db.execute("CREATE VIRTUAL TABLE passage USING fts5(text)")
                db.executemany(
                    "INSERT INTO passage(text) VALUES (?)",
                    ((t,) for t in paragraphs(doc["text"])),
                )
                db.execute("CREATE TABLE edition(revision TEXT PRIMARY KEY)")
                db.execute("INSERT INTO edition VALUES (?)", (revision,))
            db.close()
            try:
                os.link(scratch, path)
            except FileExistsError:
                pass
    return path, time.perf_counter() - start


def lookup(path, revision, question, limit=4):
    words = set(re.findall(r"[\w]+", question.lower())) - set(
        "a about all an and are at be by for from how in is it its of on or that the their this to what which with".split()
    )
    with sqlite3.connect(
        path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
    ) as db:
        if db.execute("SELECT revision FROM edition").fetchone() != (revision,):
            raise ValueError("index belongs to another revision")
        expression = " OR ".join('"' + w + '"' for w in sorted(words))
        hits = (
            db.execute(
                "SELECT rowid,text,bm25(passage) AS score FROM passage WHERE passage MATCH ? ORDER BY score,rowid LIMIT ?",
                (expression, limit),
            ).fetchall()
            if words
            else []
        )
    db.close()
    return [dict(passage=i, text=t, bm25=s) for i, t, s in hits]


def answer(store, revision, question, base):
    import mlx.core as mx
    from .v3.features import Frozen

    start = time.perf_counter()
    path, built = build(store, revision)
    hits = lookup(path, revision, question)
    found = time.perf_counter()
    f = Frozen(base)
    text, tok = f.text, f.tokenizer
    sources = "\n".join(x["text"] for x in hits)
    prompt = (
        "Use the supplied passages. If the evidence is insufficient, answer unknown.\n"
        + sources
        + "\nQuestion: "
        + question
        + "\nAnswer:"
    )
    ids = tok.encode(prompt)
    cache = text.make_cache()
    out = []
    for i in range(0, len(ids), 128):
        lg = text(mx.array([ids[i : i + 128]]), cache=cache)[:, -1]
        mx.eval(lg)
    for i in range(64):
        t = int(mx.argmax(lg))
        out.append(t)
        if t == tok.eos_token_id or "\n" in tok.decode(out):
            break
        lg = text(mx.array([[t]]), cache=cache)[:, -1]
    return dict(
        revision=revision,
        result=tok.decode(out[:-1] if out[-1] == tok.eos_token_id else out),
        evidence=hits,
        generated_ids=out,
        prompt_tokens=len(ids),
        retrieved_tokens=len(tok.encode(sources)),
        index_bytes=path.stat().st_size,
        index_ready_seconds=built,
        retrieval_seconds=found - start - built,
        seconds=time.perf_counter() - start,
    )
