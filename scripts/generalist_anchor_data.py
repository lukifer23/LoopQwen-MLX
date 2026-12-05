"""Collect verified teacher and student decisions, numerical rehearsal and natural answers."""

import json
import random
from collections import Counter, defaultdict
from hashlib import sha256

from mlx_lm.tokenizer_utils import load

from loopqwen.generalist_cli import prompt_ids
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_material import DATA, OUT, ROOT, lines
from scripts.generalist_mine import judgment
from scripts.generalist_strong_content import FOLDER as TEACHING
from scripts.generalist_strong_content import KEY, PUBLIC, STYLE

DESIGN = ROOT / "ordinary-anchor.md"
PIN = ROOT / "ordinary-anchor.json"
TRAIN = DATA / "ordinary-anchor.jsonl"
FOLDER = OUT / "ordinary-anchor"
MODES = ("positive", "anchored")
ACTORS = tuple(f"anchor-{m}-12031-1024-q8" for m in MODES)
FIT_LIMIT = ("generalist-ordinary-anchor-fit", 1650)
EVAL_LIMIT = ("generalist-ordinary-anchor-eval", 1350)


def rank(text):
    return sha256(("ordinary-anchor/12031/" + text).encode()).hexdigest()


def build():
    checked = read(TEACHING / "result.json")
    pairs = TEACHING / "disagreements.json"
    if not checked["eligible_for_matched_fit"] or checked["material"] != digest(pairs):
        raise ValueError("Stronger teacher failed the enrollment")
    calc = DATA / "calculator-learning.jsonl"
    natural = DATA / "trajectory.jsonl"
    if (
        digest(calc) != read(ROOT / "calculator-learning.json")["training"]
        or digest(natural) != read(ROOT / "trajectory-data.json")["sha256"]
    ):
        raise ValueError("Different procedural or natural corpus")
    tok = load(local_snapshot())
    prefix = tok.encode("</think>\n\n", add_special_tokens=False)
    end = tok.encode("<|im_end|>", add_special_tokens=False)
    if prefix != [248069, 271] or end != [248046]:
        raise ValueError("Different chat target tokens")
    public = {r["id"]: r for r in read(PUBLIC)}
    key = read(KEY)
    rows = []

    def add(family, source, p, a, eligible, **meta):
        rows.append(
            dict(family=family, source=source, p=p, a=a, anchor=eligible, **meta)
        )

    for r in read(pairs):
        q = public[r["id"]]
        gold = key[r["id"]]["gold"]
        winner = "student" if r["student_verdict"] is True else "teacher"
        other = "teacher" if winner == "student" else "student"
        if (
            q["group"] != r["group"]
            or q["prompt"] != r["prompt"]
            or not q["prompt"].endswith("\n\n" + STYLE[r["family"]])
            or gold != r["gold"]
            or r[winner + "_capped"]
            or judgment(r["family"], r[winner], gold) is not True
            or r[other + "_verdict"] is True
        ):
            raise ValueError(r["id"])
        p = prompt_ids(
            tok, q["prompt"].removesuffix("\n\n" + STYLE[r["family"]]), False
        )
        add(
            r["family"],
            r["group"],
            p,
            prefix + tok.encode(r[winner].strip(), add_special_tokens=False) + end,
            True,
            winner=winner,
            proposal_id=r["id"],
            alternative=r[other],
            alternative_verdict=r[other + "_verdict"],
        )
    if len(rows) != 117:
        raise ValueError("Different verified disagreement count")
    material = list(lines(calc))
    previous = {tuple(r["p"]) for r in material}
    reports = sorted(
        {r["id"] for r in material if r["family"] == "edited-report"}, key=rank
    )[:32]
    school = sorted(
        (r for r in material if r["family"] == "school-program"),
        key=lambda r: rank(r["id"]),
    )[:128]
    for r in [*school, *(r for r in material if r["id"] in reports)]:
        add(
            r["family"],
            r["id"],
            r["p"],
            r["program"],
            False,
            edition=r.get("edition"),
            query=r.get("query"),
        )
    if len(rows) != 373:
        raise ValueError("Expected all four questions on each report")
    seen = previous.union(tuple(r["p"]) for r in rows)
    buckets = defaultdict(list)
    for r in sorted(lines(natural), key=lambda r: rank(r["prompt_hash"])):
        prompt = tuple(r["p"])
        if prompt not in seen:
            seen.add(prompt)
            buckets[r["family"]].append(r)
    if len(buckets) != 8:
        raise ValueError("Missing ordinary training family")
    for i, family in enumerate(sorted(buckets)):
        for r in buckets[family][: 81 + (i < 3)]:
            a = r["a"]
            if r["boundary"] is not None:
                a = a[r["boundary"] :]
                if a[0] != 248069:
                    raise ValueError("Different reasoning boundary")
            add(family, str(r["source_id"]), r["p"], a, r["boundary"] is not None)
    random.Random(12031).shuffle(rows)
    if len(rows) != 1024 or len({tuple(r["p"]) for r in rows}) != 1024:
        raise ValueError("Expected 1024 different public prompts")
    tmp = TRAIN.with_suffix(".tmp")
    with tmp.open("w") as file:
        for r in rows:
            file.write(json.dumps(r, separators=(",", ":")) + "\n")
    tmp.replace(TRAIN)
    counts = defaultdict(Counter)
    for r in rows:
        group = counts[r["family"]]
        group["examples"] += 1
        group["tokens"] += len(r["p"]) + len(r["a"])
        group["response_tokens"] += len(r["a"])
    save(
        PIN,
        dict(
            design=digest(DESIGN),
            training=digest(TRAIN),
            sources={str(p): digest(p) for p in (calc, natural, pairs, PUBLIC, KEY)},
            families=counts,
            unique_sources=len({(r["family"], r["source"]) for r in rows}),
            verified_proposals=117,
        ),
    )
    print(counts)


if __name__ == "__main__":
    build()
