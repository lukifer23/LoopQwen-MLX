"""Materialize a source-balanced, answer-supervised general training stream."""

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from mlx_lm.tokenizer_utils import load
from loopqwen.generate_cli import render
from loopqwen.io import read, save, digest
from loopqwen.model_loader import local_snapshot

ROOT = Path("research/diagnostics/generalist")
OUT = Path("docs/measurements/generalist")
DATA = Path("data/generalist")
EXT = Path("data/research_external")
COUNT = 1536


def fingerprint(text):
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def lines(path):
    with path.open() as stream:
        yield from (json.loads(s) for s in stream if s.strip())


def rows(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
        yield from batch.to_pylist()


def build():
    tok = load(local_snapshot())
    rng = random.Random(92553)
    sources = {}
    families = defaultdict(list)
    rejected = Counter()
    seen = set()

    def source(path):
        sources[str(path)] = digest(path)
        return path

    def add(family, key, prompt, final, reason="", plain=False):
        if len(families[family]) == COUNT:
            return
        question = fingerprint(prompt)
        if (
            not final.strip()
            or question in seen
            or any(x in prompt + final for x in ("<|im_start|>", "<|im_end|>"))
        ):
            rejected[family] += 1
            return
        if plain:
            p, a = tok.encode(prompt), tok.encode(final)
        else:
            template, _ = render(tok, prompt.strip(), True)
            p = tok.encode(template)
            a = tok.encode(
                (reason.strip() + "\n" if reason.strip() else "")
                + "</think>\n\n"
                + final.strip()
                + "<|im_end|>"
            )
        if len(a) > 160 or len(p) + len(a) > 576 or not a or not p:
            rejected[family] += 1
            return
        seen.add(question)
        families[family].append(
            dict(family=family, source_id=str(key), prompt_hash=question, p=p, a=a)
        )

    gsm = list(lines(source(EXT / "gsm-train.jsonl")))
    rng.shuffle(gsm)
    for r in gsm:
        trace, answer = r["answer"].rsplit("####", 1)
        add(
            "worked-math",
            fingerprint(r["question"]),
            r["question"],
            answer,
            re.sub(r"<<.*?>>", "", trace),
        )
    articles = read(source(EXT / "source-balanced/train-squad.json"))["data"]
    rng.shuffle(articles)
    paragraphs = [(a["title"], p) for a in articles for p in a["paragraphs"]]
    rng.shuffle(paragraphs)
    for title, p in paragraphs:
        if len(families["grounded-reading"]) == COUNT:
            break
        q = rng.choice(p["qas"])
        if q["answers"]:
            add(
                "grounded-reading",
                title,
                p["context"] + "\n\n" + q["question"],
                q["answers"][0]["text"],
            )
    records = list(lines(source(EXT / "dolly/original.jsonl")))
    rng.shuffle(records)
    for r in records:
        add(
            "authored-instruction",
            fingerprint(r["instruction"]),
            r["instruction"] + ("\n\n" + r["context"] if r["context"] else ""),
            r["response"],
        )
    coqa = read(source(EXT / "coqa/coqa-train-v1.0.json"))["data"]
    rng.shuffle(coqa)
    for r in coqa:
        add(
            "story-dialogue",
            r["id"],
            r["story"] + "\n\n" + r["questions"][0]["input_text"],
            r["answers"][0]["input_text"],
        )
    hot = source(EXT / "hotpotqa/train-00000-of-00002.parquet")
    for r in rows(hot):
        if len(families["linked-reading"]) == COUNT:
            break
        c = dict(zip(r["context"]["title"], r["context"]["sentences"]))
        titles = list(dict.fromkeys(r["supporting_facts"]["title"]))
        extras = [t for t in c if t not in titles]
        if extras:
            titles.append(rng.choice(extras))
        rng.shuffle(titles)
        context = "\n".join(t + ": " + "".join(c[t][:3]) for t in titles)
        if r["answer"].casefold() not in context.casefold():
            continue
        add("linked-reading", r["id"], context + "\n\n" + r["question"], r["answer"])
    for family, filename in [
        ("written-requests", "multi_turn_reasoning_if_think"),
        ("tabular-reading", "table_gpt_Qwen3_32B_think"),
    ]:
        path = source(Path("data/smoltalk2-fc6cc210") / (filename + ".parquet"))
        for i, r in enumerate(rows(path)):
            if len(families[family]) == COUNT:
                break
            messages = r["messages"]
            for j in range(len(messages) - 1):
                user, reply = messages[j : j + 2]
                if (
                    user["role"] == "user"
                    and reply["role"] == "assistant"
                    and "</think>" in reply["content"]
                ):
                    reasoning, final = reply["content"].split("</think>", 1)
                    # Full human request plus full visible response. Only self-contained first turns.
                    if j != 0:
                        continue
                    reasoning = reasoning.removeprefix("<think>").strip()
                    add(
                        family,
                        i,
                        user["content"],
                        final,
                        reasoning if len(reasoning) < 280 else "",
                    )
                    break
    books = sorted((EXT / "source-balanced/train").glob("*.txt"))
    rng.shuffle(books)
    for book in books:
        source(book)
    for iteration in range(32):
        for book in books:
            if len(families["prose"]) == COUNT:
                break
            text = book.read_text(errors="replace")
            if len(text) < 7000:
                continue
            start = rng.randrange(2000, len(text) - 4000)
            start = text.find(" ", start) + 1
            passage = text[start : start + 1400]
            tokens = tok.encode(passage)
            if len(tokens) < 160:
                continue
            add(
                "prose",
                book.stem,
                tok.decode(tokens[:96]),
                tok.decode(tokens[96:160]),
                plain=True,
            )
        if len(families["prose"]) == COUNT:
            break
    sizes = {k: len(v) for k, v in families.items()}
    if len(sizes) != 8 or min(sizes.values()) != COUNT:
        raise ValueError(sizes)
    data = []
    for f in families.values():
        rng.shuffle(f)
    for i in range(COUNT):
        chunk = [f[i] for f in families.values()]
        rng.shuffle(chunk)
        data.extend(chunk)
    path = DATA / "training.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for r in data:
            stream.write(json.dumps(r, separators=(",", ":")) + "\n")
    tmp.replace(path)
    summary = {
        k: dict(
            rows=len(v),
            sources=len({r["source_id"] for r in v}),
            input_tokens=sum(len(r["p"]) for r in v),
            target_tokens=sum(len(r["a"]) for r in v),
        )
        for k, v in families.items()
    }
    record = dict(
        sha256=digest(path),
        rows=len(data),
        families=summary,
        rejected=dict(rejected),
        source_sha256=sources,
    )
    save(ROOT / "training.json", record)
    print(summary, flush=True)


if __name__ == "__main__":
    build()
