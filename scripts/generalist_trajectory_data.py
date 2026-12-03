"""Enroll complete training trajectories with independently checked arithmetic and cited passages."""

import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from mlx_lm.tokenizer_utils import load

from loopqwen.calculator_tool import execute
from loopqwen.generate_cli import render
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_material import DATA, EXT, ROOT, fingerprint, lines, rows
from scripts.generalist_panel import grams
from scripts.generalist_sources import verify


def build():
    tok = load(local_snapshot())
    rng = random.Random(303421)
    target_count = 512
    old = list(lines(DATA / "training.jsonl"))
    distilled = list(lines(DATA / "distill.jsonl"))
    known = {r["prompt_hash"] for r in old + distilled}
    known.update(
        r["hash"]
        for split in ("train", "validation")
        for r in lines(DATA / f"preferences-{split}.jsonl")
    )
    held = set()
    for split in ("development", "confirmation", "transfer", "field"):
        for r in read(DATA / (split + ".json")):
            held.update(grams(r["prompt_ids"], 8))
            known.add(fingerprint(r["prompt"]))
    excluded_ids = defaultdict(set)
    for r in old + distilled:
        excluded_ids[r["family"]].add(str(r["source_id"]))
    sources = {}

    pins = read(ROOT / "upstream-inputs.json")
    dialogue = read(ROOT / "trajectory-dialogue-source.json")
    pins[dialogue["local"]] = dialogue

    def source(p):
        pin = pins[str(p)]
        verify(p, pin)
        sources[str(p)] = pin["sha256"]
        return p

    samples = defaultdict(list)
    seen = defaultdict(set)
    rejects = Counter()

    def add(tag, key, question, reasoning, final, provenance, history=None):
        ph = fingerprint(question)
        if (
            ph in known
            or str(key) in seen[tag]
            or not reasoning.strip()
            or not final.strip()
        ):
            return False
        if any(
            t in question + reasoning + final
            for t in ("<|im_", "<think>", "</think>", "<|endoftext|>")
        ):
            return False
        text = (
            tok.apply_chat_template(
                history + [{"role": "user", "content": question}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            if history is not None
            else render(tok, question.strip(), True)[0]
        )
        prompt = tok.encode(text)
        if grams(prompt, 1) & held:
            rejects["overlap"] += 1
            return False
        a = tok.encode(
            reasoning.strip() + "\n</think>\n\n" + final.strip() + "<|im_end|>"
        )
        cut = a.index(248069)
        if len(prompt) + len(a) > 1536 or len(a) - cut > 768:
            rejects["length"] += 1
            return False
        samples[tag].append(
            {
                "family": tag,
                "source_id": str(key),
                "prompt_hash": ph,
                "p": prompt,
                "a": a,
                "boundary": cut,
                "provenance": provenance,
            }
        )
        seen[tag].add(str(key))
        known.add(ph)
        return True

    base = Path("data/smoltalk2-fc6cc210")
    for tag, oldtag, file in (
        ("written-instructions", "written-requests", "multi_turn_reasoning_if_think"),
        ("table-reasoning", "tabular-reading", "table_gpt_Qwen3_32B_think"),
        (
            "everyday-conversations",
            None,
            "smoltalk_everyday_convs_reasoning_Qwen3_32B_think",
        ),
    ):
        for i, r in enumerate(rows(source(base / (file + ".parquet")))):
            if oldtag and (str(i) in excluded_ids[oldtag] or rng.random() > 0.55):
                continue
            messages = r["messages"]
            if any(
                m["role"] != ("user" if j % 2 == 0 else "assistant")
                for j, m in enumerate(messages)
            ):
                continue
            turns = (
                list(range(2, len(messages) - 1, 2))
                if tag == "everyday-conversations"
                else [0]
            )
            rng.shuffle(turns)
            for j in turns:
                if j + 1 >= len(messages):
                    continue
                answer_text = messages[j + 1]["content"].strip()
                if (
                    not answer_text.startswith("<think>")
                    or answer_text.count("</think>") != 1
                ):
                    continue
                work, answer = answer_text.removeprefix("<think>").split("</think>")
                history = []
                for preceding in messages[:j]:
                    visible = preceding["content"]
                    if preceding["role"] == "assistant":
                        visible = visible.partition("</think>")[2].strip()
                    history.append({"role": preceding["role"], "content": visible})
                if any(not m["content"] for m in history):
                    continue
                if add(
                    tag,
                    i,
                    messages[j]["content"],
                    work,
                    answer,
                    "publisher synthetic complete reply with visible conversation history"
                    if history
                    else "publisher synthetic complete first turn",
                    history=history or None,
                ):
                    break
            if len(samples[tag]) == target_count:
                break

    gsm = list(lines(source(EXT / "gsm-train.jsonl")))
    rng.shuffle(gsm)
    for r in gsm:
        work, final = r["answer"].rsplit("####", 1)
        eqs = re.findall(r"<<([^<>]+)>>", work)
        if not eqs or len(eqs) > 12 or any("=" not in e for e in eqs):
            continue
        try:
            result = execute([e.replace(",", "") for e in eqs], check_equalities=True)
            if result[-1] != execute([final.strip().replace(",", "")])[0]:
                continue
        except (ValueError, SyntaxError, ArithmeticError):
            continue
        add(
            "worked-arithmetic",
            fingerprint(r["question"]),
            r["question"],
            re.sub(r"<<[^<>]+>>", "", work),
            final,
            "publisher worked solution, all annotated equalities and final value executed",
        )
        if len(samples["worked-arithmetic"]) == target_count:
            break

    reports = read(source(EXT / "tatqa/tatqa_dataset_train.json"))
    rng.shuffle(reports)
    for r in reports:
        key = r["table"]["uid"]
        if key in excluded_ids["checked-report"]:
            continue
        table = "\n".join(" | ".join(map(str, line)) for line in r["table"]["table"])
        for q in r["questions"]:
            if q["answer_type"] != "arithmetic" or q["answer_from"] != "table":
                continue
            expr = (
                q["derivation"]
                .strip()
                .translate(str.maketrans({"−": "-", "×": "*", "÷": "/", ",": None}))
            )
            try:
                value = float(execute([expr])[0])
                expected = float(q["answer"])
            except (TypeError, ValueError, SyntaxError, ArithmeticError):
                continue
            if (
                q["scale"] == "percent"
                and not math.isclose(value, expected, abs_tol=0.006)
                and math.isclose(100 * value, expected, abs_tol=0.006)
            ):
                expr = "(" + expr + ") * 100"
                value *= 100
            if not math.isclose(value, expected, abs_tol=0.006):
                continue
            unit = (
                "%"
                if q["scale"] == "percent"
                else (" " + q["scale"] if q["scale"] else "")
            )
            if add(
                "report-arithmetic",
                key,
                table + "\n\n" + q["question"],
                expr + " = " + str(q["answer"]),
                str(q["answer"]) + unit,
                "publisher training report and derivation, independently executed at published precision",
            ):
                break
        if len(samples["report-arithmetic"]) == target_count:
            break

    for r in rows(source(EXT / "hotpotqa/train-00000-of-00002.parquet")):
        if r["id"] in excluded_ids["linked-reading"] or rng.random() > 0.15:
            continue
        c = dict(zip(r["context"]["title"], r["context"]["sentences"], strict=True))
        facts = r["supporting_facts"]
        proof = [(t, n) for t, n in zip(facts["title"], facts["sent_id"], strict=True)]
        if not proof or any(t not in c or n < 0 or n >= len(c[t]) for t, n in proof):
            continue
        titles = list(dict.fromkeys(t for t, _ in proof))
        distractors = [t for t in c if t not in titles]
        if distractors:
            titles.append(rng.choice(distractors))
        rng.shuffle(titles)
        passages = "\n".join(
            t + ": " + " ".join(s.strip() for s in c[t]) for t in titles
        )
        reasoning = "\n".join(t + ": " + c[t][n].strip() for t, n in proof)
        if (
            r["answer"].lower() not in ("yes", "no")
            and r["answer"].casefold()
            not in (reasoning + " " + " ".join(titles)).casefold()
        ):
            continue
        add(
            "grounded-reading",
            r["id"],
            passages + "\n\n" + r["question"],
            reasoning,
            r["answer"],
            "publisher supporting sentence indexes reproduced from presented passages",
        )
        if len(samples["grounded-reading"]) == target_count:
            break

    with source(EXT / "esnli_train_1.csv").open() as stream:
        for r in csv.DictReader(stream):
            key = r["pairID"].split("#")[0]
            if key in excluded_ids["grounded-inference"] or rng.random() > 0.22:
                continue
            label = {
                "neutral": "uncertain",
                "entailment": "true",
                "contradiction": "false",
            }.get(r["gold_label"])
            if label:
                add(
                    "inference",
                    key,
                    r["Sentence1"]
                    + "\nClaim: "
                    + r["Sentence2"]
                    + "\nDoes the description make the claim true, false, or uncertain?",
                    r["Explanation_1"],
                    label,
                    "publisher human entailment label and explanation",
                )
            if len(samples["inference"]) == target_count:
                break
    # Both conditions rehearse exactly the same prose and cached Base distributions.
    for j, r in enumerate(distilled[:4096]):
        if r["family"] == "language-retention":
            samples["prose-rehearsal"].append(
                dict(
                    r,
                    family="prose-rehearsal",
                    boundary=None,
                    distill_index=j,
                    provenance="previously seen prose and verified Base probabilities",
                )
            )
    counts = {k: len(v) for k, v in samples.items()}
    if len(counts) != 8 or set(counts.values()) != {target_count}:
        raise ValueError(counts)
    for pool in samples.values():
        rng.shuffle(pool)
    output = []
    for i in range(target_count):
        batch = [v[i] for v in samples.values()]
        rng.shuffle(batch)
        output.extend(batch)
    if len({r["prompt_hash"] for r in output}) != len(output):
        raise ValueError("Duplicate trajectory prompt")
    dest = DATA / "trajectory.jsonl"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for r in output:
            stream.write(json.dumps(r, separators=(",", ":")) + "\n")
    tmp.replace(dest)
    stats = {}
    for family, vs in samples.items():
        sizes = [len(r["p"]) + len(r["a"]) for r in vs]
        stats[family] = {
            "rows": len(vs),
            "distinct_sources": len({v["source_id"] for v in vs}),
            "input_tokens": sum(len(v["p"]) for v in vs),
            "target_tokens": sum(len(v["a"]) for v in vs),
            "reasoning_tokens": sum(v["boundary"] or 0 for v in vs),
            "sequence_p10_median_p90": np.quantile(sizes, [0.1, 0.5, 0.9]).tolist(),
            "max_sequence": max(sizes),
        }
    save(
        ROOT / "trajectory-data.json",
        {
            "sha256": digest(dest),
            "source_files": sources,
            "counts": stats,
            "rejected": rejects,
            "rehearsal_source": digest(DATA / "distill.jsonl"),
            "seed": 303421,
        },
    )
    print(stats, flush=True)


if __name__ == "__main__":
    build()
