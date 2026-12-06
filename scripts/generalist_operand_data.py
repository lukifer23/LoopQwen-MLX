"""Build the matched token schedules and locate the supervised choices in native prompts."""

import ast
import hashlib
import json
import random
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from loopqwen.generate_cli import render
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_calculator_data import PIN as CALC_PIN
from scripts.generalist_calculator_data import TRAIN as CALC
from scripts.generalist_decision_teacher import PIN as GUIDED_PIN
from scripts.generalist_decision_teacher import SOURCE
from scripts.generalist_decision_teacher import schedule as mixed
from scripts.generalist_delivery_fit import positions
from scripts.generalist_filing_fit import PIN as FILING_PIN
from scripts.generalist_filing_fit import TRAIN as FILING
from scripts.generalist_material import DATA, OUT, ROOT, fingerprint, lines
from scripts.generalist_school_programs import DEST as SCHOOL
from scripts.generalist_school_programs import POOL, public_values
from scripts.generalist_school_programs import SOURCE as PUBLISHER

DESIGN = ROOT / "operand-alignment.md"
PIN = DESIGN.with_suffix(".json")
FOLDER = OUT / DESIGN.stem
TRAIN = DATA / "operand-alignment.json"
SEEDS = (62213, 73417)
MODES = ("hard", "aligned")
FIT = ("operand-alignment-fit", 3600)
EVAL = ("operand-alignment-eval", 2400)
ARMS = tuple(f"operand-{mode}-{seed}-1536-q8" for seed in SEEDS for mode in MODES)


def ranked(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def token_at(offsets, char):
    for i, (a, b) in enumerate(offsets):
        if a <= char < b:
            return i
    raise ValueError(("Character has no token", char))


def example(tok, r, question, record):
    template = render(tok, question, True)[0]
    public = tok(template, return_offsets_mapping=True, add_special_tokens=False)
    if public.input_ids != r["p"] or template.count(question) != 1:
        raise ValueError("Re-rendered prompt changed")
    off = template.index(question)
    choices = sorted(
        (end, start, value)
        for value, spans in public_values(question).items()
        for start, end in spans
    )
    keys = [token_at(public.offset_mapping, off + end - 1) for end, _, _ in choices]
    if len(set(keys)) != len(keys):
        raise ValueError("Collapsed public mention keys")
    steps = record["steps"]
    work = [f"r{i} = {step}" for i, step in enumerate(steps, 1)]
    call = json.dumps(
        {"name": "calculate", "arguments": {"steps": steps}}, separators=(",", ":")
    )
    text = "\n".join(work) + "\n</think>\n\n" + call + "<|im_end|>"
    target = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    uses = []
    offset = 0
    for i, (line, step, literals) in enumerate(
        zip(work, steps, record["public_operands"], strict=True), 1
    ):
        verified = {
            v["literal"]: {tuple(span) for span in v["spans"]} for v in literals
        }
        seen = set()
        for node in sorted(
            (
                v
                for v in ast.walk(ast.parse(step, mode="eval"))
                if isinstance(v, ast.Constant)
            ),
            key=lambda v: v.col_offset,
        ):
            raw = ast.get_source_segment(step, node)
            if raw in seen:
                continue
            seen.add(raw)
            mask = [
                Fraction(raw) == val and (start, end) in verified[raw]
                for end, start, val in choices
            ]
            if not any(mask):
                raise ValueError("Unattested operand")
            if all(mask):
                continue
            j = token_at(
                target.offset_mapping, offset + len(f"r{i} = ") + node.col_offset
            )
            uses.append({"at": len(r["p"]) + j - 1, "positive": mask})
        offset += len(line) + 1
    return {
        "family": "school-program",
        "source": r["source_id"],
        "compact": r["p"],
        "a": target.input_ids,
        "keys": keys,
        "uses": uses,
    }


def schedule(seed):
    rows = read(TRAIN)
    random.Random(seed).shuffle(rows)
    return rows


def build():
    files = [
        SCHOOL,
        POOL,
        PUBLISHER,
        CALC,
        FILING,
        mixed(48109),
        SOURCE,
        Path(__file__),
        Path("scripts/generalist_operand_fit.py"),
        Path("scripts/generalist_optimizer.py"),
        Path("scripts/generalist_delivery_fit.py"),
    ]
    school = read(SCHOOL)
    if (
        digest(POOL) != read(ROOT / "trajectory-data.json")["sha256"]
        or digest(PUBLISHER) != school["source"]
        or digest(CALC) != read(CALC_PIN)["training"]
        or digest(FILING) != read(FILING_PIN)["training"]
        or digest(mixed(48109)) != read(GUIDED_PIN)["schedules"][str(mixed(48109))]
        or digest(SOURCE) != read(GUIDED_PIN)["parent"]
    ):
        raise ValueError("Upstream training material changed")
    books = [r for r in read(mixed(48109)) if r["family"].startswith("raw-")]
    finance = [
        {
            "family": r["family"],
            "source": r["id"],
            "edition": r["edition"],
            "query": r["query"],
            "compact": r["p"],
            "a": r["program"],
        }
        for r in lines(CALC)
        if r["family"] in {"edited-report", "stable-cell"}
    ]
    proposals = sorted((r for r in lines(FILING) if "proposal_id" in r), key=ranked)[
        :64
    ]
    natural = defaultdict(list)
    schools = {
        r["source_id"]: r for r in lines(POOL) if r["family"] == "worked-arithmetic"
    }
    for r in lines(POOL):
        if r["family"] != "worked-arithmetic":
            natural[r["family"]].append(
                {
                    "family": r["family"],
                    "source": r["source_id"],
                    "compact": r["p"],
                    "a": r["a"],
                }
            )
    prose = [r for group in natural.values() for r in sorted(group, key=ranked)[:64]]
    questions = {fingerprint(r["question"]): r["question"] for r in lines(PUBLISHER)}
    tok = AutoTokenizer.from_pretrained(local_snapshot(), local_files_only=True)
    arithmetic = [
        example(tok, schools[k], questions[k], school["accepted"][k])
        for k in sorted(school["accepted"])[:256]
    ]
    if [len(g) for g in (books, finance, proposals, prose, arithmetic)] != [
        256,
        512,
        64,
        448,
        256,
    ]:
        raise ValueError("Training mixture changed")
    rows = arithmetic + prose + books + finance + proposals
    if len({tuple(r["compact"]) for r in rows}) != len(rows):
        raise ValueError("Repeated native prompt")
    save(TRAIN, rows)
    lengths = [len(r["compact"]) + len(r["a"]) - 1 for r in rows]
    save(
        PIN,
        {
            "design": digest(DESIGN),
            "inputs": {str(p): digest(p) for p in files},
            "training": digest(TRAIN),
            "orders": {str(s): ranked([ranked(r) for r in schedule(s)]) for s in SEEDS},
            "rows": len(rows),
            "families": Counter(r["family"] for r in rows),
            "source_ids": len({r["source"] for r in rows}),
            "eligible_rows": sum(bool(r.get("uses")) for r in rows),
            "decisions": sum(len(r.get("uses", [])) for r in rows),
            "shifted": sum(lengths),
            "targets": sum(len(positions(r)) for r in rows),
            "length_min_median_p95_max": np.quantile(
                lengths, [0, 0.5, 0.95, 1]
            ).tolist(),
        },
    )
    print(
        {
            k: v
            for k, v in read(PIN).items()
            if k not in ("inputs", "orders", "training", "design")
        }
    )


if __name__ == "__main__":
    build()
