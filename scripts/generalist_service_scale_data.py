"""Build a shared source-balanced training corpus with compact and full reference working."""

import csv
import json
import random
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from transformers import AutoTokenizer

from loopqwen.calculator_tool import execute
from loopqwen.generate_cli import render
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_delivery_fit import positions
from scripts.generalist_material import DATA, EXT, OUT, ROOT, fingerprint, lines, rows
from scripts.generalist_operand_data import TRAIN as PRIOR
from scripts.generalist_school_programs import SOURCE as SCHOOL
from scripts.generalist_sources import verify
from scripts.rule_dialogue_material import OUT_OF_SCOPE

TRAIN = DATA / "service-scale.json"
PIN = ROOT / "service-scale-data.json"
BALANCE = {
    "school-program": 1536,
    "science": 1024,
    "story": 512,
    "linked-reading": 512,
    "writing": 1024,
    "edited-report": 256,
    "stable-cell": 256,
    "book": 384,
    "documentation": 128,
    "commonsense": 256,
    "inference": 256,
}


def shuffled(values, tag):
    seq = list(values)
    random.Random("service-scale/" + tag).shuffle(seq)
    return seq


def build():
    tok = AutoTokenizer.from_pretrained(local_snapshot(), local_files_only=True)
    pools = [DATA / (s + ".jsonl") for s in ("training", "distill", "trajectory")]
    previously = {str(r["source_id"]) for f in pools for r in lines(f)}
    protected = set()
    cohort_paths = [
        DATA / (s + ".json")
        for s in ("development", "confirmation", "transfer", "field")
    ]
    for p in cohort_paths:
        for r in read(p):
            protected.update(map(str, (r["group"], r.get("key", ""), r["id"])))
    files = [
        *pools,
        *cohort_paths,
        PRIOR,
        SCHOOL,
        DATA / "remaining-linked-school.json",
        EXT / "qasc/qasc_dataset.tar.gz",
        EXT / "dolly/original.jsonl",
        EXT / "coqa/coqa-train-v1.0.json",
        EXT / "hotpotqa/train-00000-of-00002.parquet",
        EXT / "winogrande/source.zip",
        EXT / "esnli_train_1.csv",
    ]
    trusted = read(ROOT / "upstream-inputs.json")
    for p in files:
        if str(p) in trusted:
            verify(p, trusted[str(p)])
    bank = defaultdict(list)
    hashes = set()
    rejected = Counter()
    raw_checks = Counter()

    def add(family, key, prompt, final, full="", brief="", *, provenance=None):
        if len(bank[family]) >= BALANCE[family]:
            return False
        if (
            not final.strip()
            or key in protected
            or any(
                s in prompt + final + full + brief
                for s in ("<|im_", "<think>", "</think>")
            )
            or OUT_OF_SCOPE.search(prompt + " " + final)
        ):
            rejected[family + "/out-of-scope-or-invalid"] += 1
            return False
        p = tok.encode(render(tok, prompt.strip(), True)[0], add_special_tokens=False)

        def target(work):
            return tok.encode(
                (work.strip() + "\n" if work.strip() else "")
                + "</think>\n\n"
                + final.strip()
                + "<|im_end|>",
                add_special_tokens=False,
            )

        a, b = target(brief), target(full)
        if (
            len(p) + max(len(a), len(b)) > 1536
            or max(len(a), len(b)) > 768
            or tuple(p) in hashes
        ):
            rejected[family + "/length-or-duplicate"] += 1
            return False
        rec = {"family": family, "source": key, "compact": p, "a": a}
        if a != b:
            rec["full_answer"] = b
        if provenance is not None:
            rec["provenance"] = provenance
        bank[family].append(rec)
        hashes.add(tuple(p))
        return True

    pool = read(DATA / "remaining-linked-school.json")
    proof = read(OUT / "school-programs/remaining.json")
    if proof["records_sha256"] != digest(
        DATA / "remaining-linked-school.json"
    ) or proof["publisher"] != digest(SCHOOL):
        raise ValueError("Unverified program pool")
    qs = {fingerprint(r["question"]): r for r in lines(SCHOOL)}
    for key in shuffled(sorted(pool), "arithmetic"):
        r = qs[key]
        program = pool[key]
        work, number = r["answer"].rsplit("####", 1)
        if str(execute(program["steps"])[-1]) != program["exact_values"][-1]:
            raise ValueError(key)
        visible = json.dumps(
            {"name": "calculate", "arguments": {"steps": program["steps"]}},
            separators=(",", ":"),
        )
        if add(
            "school-program",
            key,
            r["question"],
            visible,
            re.sub(r"<<[^<>]+>>", "", work),
            provenance={"steps": len(program["steps"]), "answer": number.strip()},
        ):
            raw_checks["executed_school_programs"] += 1
        if len(bank["school-program"]) == BALANCE["school-program"]:
            break
    with tarfile.open(EXT / "qasc/qasc_dataset.tar.gz") as archive:
        qsci = list(map(json.loads, archive.extractfile("QASC_Dataset/train.jsonl")))
    for r in shuffled(qsci, "science"):
        if r["id"] in previously:
            continue
        choices = {v["label"]: v["text"] for v in r["question"]["choices"]}
        gold = r["answerKey"]
        assert gold in choices and len(choices) == 8
        if add(
            "science",
            r["id"],
            r["formatted_question"] + "\nSelect the best option.",
            gold,
            r["fact1"] + " " + r["fact2"],
            r["combinedfact"],
        ):
            raw_checks["published_science_choices"] += 1
        if len(bank["science"]) == BALANCE["science"]:
            break
    stories = read(EXT / "coqa/coqa-train-v1.0.json")["data"]
    for r in shuffled(stories, "stories"):
        if r["id"] in previously:
            continue
        q, a = r["questions"][0], r["answers"][0]
        if (
            q["turn_id"] != a["turn_id"]
            or r["story"][a["span_start"] : a["span_end"]] != a["span_text"]
            or not a["span_text"].strip()
        ):
            continue
        if add(
            "story",
            r["id"],
            r["story"] + "\n\n" + q["input_text"],
            a["input_text"],
            a["span_text"],
        ):
            raw_checks["matched_story_spans"] += 1
        if len(bank["story"]) == BALANCE["story"]:
            break
    for r in rows(EXT / "hotpotqa/train-00000-of-00002.parquet"):
        if r["id"] in previously:
            continue
        ctx = dict(zip(r["context"]["title"], r["context"]["sentences"], strict=True))
        facts = r["supporting_facts"]
        try:
            evidence = [
                (t, ctx[t][i])
                for t, i in zip(facts["title"], facts["sent_id"], strict=True)
                if i >= 0
            ]
        except (KeyError, IndexError):
            continue
        titles = list(dict.fromkeys(t for t, _ in evidence))
        gold = r["answer"].strip()
        if (
            len(titles) != 2
            or gold.lower() in ("yes", "no")
            or not any(
                gold.casefold() in (t + " " + sentence).casefold()
                for t, sentence in evidence
            )
        ):
            continue
        distractors = [t for t in ctx if t not in titles and ctx[t]]
        if not distractors:
            continue
        excerpts = [
            t + ": " + " ".join(s for title, s in evidence if title == t)
            for t in titles
        ]
        distractor = shuffled(distractors, r["id"])[0]
        excerpts.append(distractor + ": " + ctx[distractor][0])
        if add(
            "linked-reading",
            r["id"],
            "\n".join(shuffled(excerpts, r["id"])) + "\n\n" + r["question"],
            gold,
            " ".join(s for _, s in evidence),
            " / ".join(titles),
        ):
            raw_checks["linked_supported_spans"] += 1
        if len(bank["linked-reading"]) == BALANCE["linked-reading"]:
            break
    by_category = defaultdict(list)
    for r in lines(EXT / "dolly/original.jsonl"):
        by_category[r["category"]].append(r)
    if len(by_category) != 8:
        raise ValueError("Unexpected publisher categories")
    for category, rs in sorted(by_category.items()):
        count = 0
        for r in shuffled(rs, category):
            key = fingerprint(r["instruction"])
            if key in previously:
                continue
            if add(
                "writing",
                key,
                r["instruction"] + ("\n\n" + r["context"] if r["context"] else ""),
                r["response"],
                provenance={"category": category},
            ):
                count += 1
            if count == 128:
                break
        if count != 128:
            raise ValueError(category)
    with ZipFile(EXT / "winogrande/source.zip") as archive:
        wino = list(map(json.loads, archive.open("winogrande_1.1/train_xl.jsonl")))
    for r in shuffled(wino, "coreference"):
        if r["qID"] in previously or r["sentence"].count("_") != 1:
            continue
        opts = [r["option1"], r["option2"]]
        if r["answer"] not in ("1", "2") or opts[0] == opts[1]:
            continue
        add(
            "commonsense",
            r["qID"],
            r["sentence"]
            + "\nWhich expression fills the blank?\nA. "
            + opts[0]
            + "\nB. "
            + opts[1],
            "AB"[int(r["answer"]) - 1],
        )
        if len(bank["commonsense"]) == BALANCE["commonsense"]:
            break
    labels = {"entailment": "true", "contradiction": "false", "neutral": "uncertain"}
    with (EXT / "esnli_train_1.csv").open() as f:
        for r in csv.DictReader(f):
            if (
                r["pairID"] in previously
                or r["gold_label"] not in labels
                or not r["Explanation_1"].strip()
            ):
                continue
            add(
                "inference",
                r["pairID"],
                r["Sentence1"]
                + "\nStatement: "
                + r["Sentence2"]
                + "\nIs the statement true, false or uncertain given the premise?",
                labels[r["gold_label"]],
                r["Explanation_1"],
            )
            if len(bank["inference"]) == BALANCE["inference"]:
                break

    def reuse(family, row):
        val = {
            k: v
            for k, v in row.items()
            if k
            in ("compact", "a", "source", "edition", "query", "offset", "token_offset")
        }
        val["family"] = family
        key = tuple(val["compact"])
        if key in hashes:
            return False
        hashes.add(key)
        bank[family].append(val)
        return True

    for r in read(PRIOR):
        if r["family"] in ("edited-report", "stable-cell"):
            reuse(r["family"], r)
        if r["family"] == "raw-technical":
            reuse("documentation", r)
    for r in shuffled(
        [r for r in lines(DATA / "training.jsonl") if r["family"] == "prose"], "books"
    ):
        reuse("book", {"source": r["source_id"], "compact": r["p"], "a": r["a"]})
        if len(bank["book"]) == BALANCE["book"]:
            break
    counts = {k: len(v) for k, v in bank.items()}
    if counts != BALANCE:
        raise ValueError((counts, BALANCE))
    records = [r for k in sorted(bank) for r in bank[k]]
    if len(hashes) != 6144:
        raise ValueError("Repeated training prompts")
    exact_overlap = {
        p.stem: sum(tuple(r["prompt_ids"]) in hashes for r in read(p))
        for p in cohort_paths
    }
    if any(exact_overlap.values()):
        raise ValueError(("Public evaluation duplicated in training", exact_overlap))
    for rec in records:
        if "full_answer" in rec:
            brief, full = rec["a"], rec["full_answer"]
            if brief[brief.index(248069) :] != full[full.index(248069) :]:
                raise ValueError("Visible answer tokens differ")
    save(TRAIN, records)
    measured = {}
    for mode in ("compact", "full"):
        sizes = []
        targets = 0
        for r in records:
            a = r.get("full_answer", r["a"]) if mode == "full" else r["a"]
            sizes.append(len(r["compact"]) + len(a) - 1)
            targets += len(positions({**r, "a": a}))
        measured[mode] = {
            "shifted": sum(sizes),
            "targets": targets,
            "length_min_median_p95_max": np.quantile(sizes, [0, 0.5, 0.95, 1]).tolist(),
        }
    save(
        PIN,
        {
            "source_code": digest(Path("scripts/generalist_service_scale_data.py")),
            "training": digest(TRAIN),
            "source_files": {str(p): digest(p) for p in files},
            "rows": len(records),
            "families": counts,
            "distinct_source_ids": {
                k: len({r["source"] for r in v}) for k, v in bank.items()
            },
            "checked": raw_checks,
            "rejections": rejected,
            "alternate_working_rows": sum("full_answer" in r for r in records),
            "exposure": measured,
            "evaluation_prompt_matches": exact_overlap,
            "scope": "Raw publisher texts and token rows stay local. Both conditions have identical prompts, final answer bodies, source order and optimizer update count. They differ in whether published working is included or compressed. The compact action target emits the executable arithmetic once. Research data use the respective publisher training splits and prior qualified financial, book and technical rehearsal rows.",
        },
    )
    print(counts, raw_checks, measured, flush=True)


if __name__ == "__main__":
    build()
