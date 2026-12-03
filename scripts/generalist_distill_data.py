"""Build broader checked reasoning targets without consuming any evaluation answers."""

import csv
import json
import math
import random
import re
import tarfile
from collections import Counter, defaultdict

from mlx_lm.tokenizer_utils import load
from loopqwen.calculator_tool import execute
from loopqwen.generate_cli import render
from loopqwen.io import read, save, digest
from loopqwen.model_loader import local_snapshot
from scripts.generalist_material import DATA, EXT, ROOT, fingerprint, lines, rows
from scripts.generalist_panel import grams

N = 1024


def build():
    tok = load(local_snapshot())
    rng = random.Random(715087)
    original = list(lines(DATA / "training.jsonl"))
    used = {r["prompt_hash"] for r in original}
    held = set()
    locked = set()
    for split in ("development", "confirmation", "transfer", "field"):
        for r in read(DATA / (split + ".json")):
            held.update(grams(r["prompt_ids"], 8))
            locked.add(fingerprint(r["prompt"]))
    families = defaultdict(list)
    reject = Counter()
    sources = {}

    def path(p):
        sources[str(p)] = digest(p)
        return p

    def add(tag, key, prompt, final, reason="", *, plain=False):
        if len(families[tag]) >= N:
            return
        hashed = fingerprint(prompt)
        if hashed in used or hashed in locked or not final.strip():
            return
        rendered = prompt + "\nAnswer:" if plain else render(tok, prompt, True)[0]
        p = tok.encode(rendered)
        if grams(p, 1) & held:
            reject["overlap"] += 1
            return
        a = tok.encode(
            (" " + (reason + "\n" if reason else "") + final + "<|endoftext|>")
            if plain
            else (
                (reason + "\n" if reason else "")
                + "</think>\n\n"
                + final
                + "<|im_end|>"
            )
        )
        if len(p) + len(a) > 1024 or len(a) > 512:
            reject["length"] += 1
            return
        families[tag].append(
            dict(
                family=tag,
                source_id=key,
                p=p,
                a=a,
                prompt_hash=hashed,
                teacher="instruction",
            )
        )
        used.add(hashed)

    records = read(path(EXT / "tatqa/tatqa_dataset_train.json"))
    rng.shuffle(records)
    for r in records:
        qlist = list(r["questions"])
        rng.shuffle(qlist)
        for q in qlist:
            if q["answer_type"] != "arithmetic":
                continue
            expr = (
                q["derivation"]
                .strip()
                .replace(",", "")
                .replace("−", "-")
                .replace("×", "*")
                .replace("÷", "/")
            )
            try:
                v = float(execute([expr])[-1])
                g = float(q["answer"])
            except (TypeError, ValueError, SyntaxError, ZeroDivisionError):
                continue
            if (
                q["scale"] == "percent"
                and not math.isclose(v, g, abs_tol=0.006)
                and math.isclose(100 * v, g, abs_tol=0.006)
            ):
                expr = "(" + expr + ") * 100"
                v *= 100
            if not math.isclose(v, g, abs_tol=0.006):
                continue
            table = "\n".join(" | ".join(map(str, t)) for t in r["table"]["table"])
            narrative = "\n".join(
                p["text"] for p in r["paragraphs"] if p["order"] in q["rel_paragraphs"]
            )
            final = str(q["answer"]) + (
                "%"
                if q["scale"] == "percent"
                else " " + q["scale"]
                if q["scale"]
                else ""
            )
            add(
                "checked-report",
                r["table"]["uid"],
                (narrative + "\n" + table).strip() + "\n\n" + q["question"],
                final,
                expr + " = " + str(q["answer"]),
                plain=rng.random() < 0.18,
            )
            break
    gsm = list(lines(path(EXT / "gsm-train.jsonl")))
    rng.shuffle(gsm)
    for r in gsm:
        if len(families["checked-math"]) == N:
            break
        checks = re.findall(r"<<([^<>]+)>>", r["answer"])
        try:
            if not checks or any("=" not in x for x in checks):
                continue
            for c in checks:
                execute([c.replace(",", "")], check_equalities=True)
        except (SyntaxError, ValueError, ZeroDivisionError):
            continue
        trace, answer = r["answer"].rsplit("####", 1)
        add(
            "checked-math",
            fingerprint(r["question"]),
            r["question"],
            answer.strip(),
            re.sub(r"<<.*?>>", "", trace).strip(),
            plain=rng.random() < 0.2,
        )
    with path(EXT / "esnli_train_1.csv").open() as f:
        unique = set()
        for r in csv.DictReader(f):
            key = r["pairID"].split("#")[0]
            if key in unique:
                continue
            unique.add(key)
            label = {
                "neutral": "uncertain",
                "entailment": "true",
                "contradiction": "false",
            }.get(r["gold_label"])
            if label and r["Explanation_1"]:
                add(
                    "grounded-inference",
                    key,
                    r["Sentence1"]
                    + "\nClaim: "
                    + r["Sentence2"]
                    + "\nDoes the description make the claim true, false, or uncertain?",
                    label,
                    r["Explanation_1"],
                    plain=rng.random() < 0.2,
                )
            if len(families["grounded-inference"]) == N:
                break
    with tarfile.open(path(EXT / "qasc/qasc_dataset.tar.gz")) as z:
        raw = [json.loads(x) for x in z.extractfile("QASC_Dataset/train.jsonl")]
        rng.shuffle(raw)
        for r in raw:
            if len(families["explained-science"]) == N:
                break
            add(
                "explained-science",
                r["id"],
                r["formatted_question"] + "\nSelect the best option.",
                r["answerKey"],
                r["fact1"].rstrip(".") + ". " + r["fact2"],
                plain=rng.random() < 0.2,
            )
    human = list(lines(path(EXT / "dolly/original.jsonl")))
    rng.shuffle(human)
    for r in human:
        if len(families["extended-instruction"]) == N:
            break
        if len(r["response"].split()) < 40:
            continue
        add(
            "extended-instruction",
            fingerprint(r["instruction"]),
            r["instruction"] + ("\n\n" + r["context"] if r["context"] else ""),
            r["response"],
            plain=rng.random() < 0.15,
        )
    chat = path(
        DATA.parent / "smoltalk2-fc6cc210/multi_turn_reasoning_if_think.parquet"
    )
    for i, r in enumerate(rows(chat)):
        if len(families["extended-writing"]) == N:
            break
        a, b = r["messages"][:2]
        if (
            a["role"] != "user"
            or b["role"] != "assistant"
            or "</think>" not in b["content"]
        ):
            continue
        rationale, final = b["content"].split("</think>", 1)
        if len(final.split()) < 45:
            continue
        reason = rationale.removeprefix("<think>").strip()
        add(
            "extended-writing",
            i,
            a["content"],
            final.strip(),
            reason if len(reason) < 500 else "",
        )
    # These are broad rehearsal data from beyond the common 3072-example parent.
    material = original[3072:]
    rng.shuffle(material)
    for r in material:
        dest = "language-retention" if r["family"] == "prose" else "broad-rehearsal"
        if len(families[dest]) == N or grams(r["p"], 1) & held:
            continue
        families[dest].append(
            dict(
                r,
                family=dest,
                teacher="base" if dest == "language-retention" else "instruction",
            )
        )
    counts = {k: len(v) for k, v in families.items()}
    if len(counts) != 8 or min(counts.values()) < N:
        raise ValueError(counts)
    out = []
    for v in families.values():
        rng.shuffle(v)
    for i in range(N):
        vs = [v[i] for v in families.values()]
        rng.shuffle(vs)
        out.extend(vs)
    f = DATA / "distill.jsonl"
    tmp = f.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for r in out:
            stream.write(json.dumps(r, separators=(",", ":")) + "\n")
    tmp.replace(f)
    save(
        ROOT / "distill-data.json",
        dict(
            sha256=digest(f),
            sources=sources,
            rejected=dict(reject),
            families={
                k: dict(
                    n=len(v),
                    sources=len({r["source_id"] for r in v}),
                    targets=sum(len(r["a"]) for r in v),
                    inputs=sum(len(r["p"]) for r in v),
                )
                for k, v in families.items()
            },
        ),
    )
    print(counts, flush=True)


if __name__ == "__main__":
    build()
