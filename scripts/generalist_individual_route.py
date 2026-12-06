"""Route individual requests using previously verified training disagreements."""

import argparse
import hashlib
import sqlite3
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from mlx_lm.tokenizer_utils import load

from loopqwen.answer_revision import proposed
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from loopqwen.procedure_retrieval import lookup
from scripts.generalist_larger_retry import (
    BASE,
    LARGE,
    LONG,
    batches,
    flags,
    paired_sources,
)
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_service_retry import ARMS, COHORT, FIRST, PUBLIC
from scripts.generalist_strong_content import FOLDER as TUTOR
from scripts.generalist_strong_content import PIN, STYLE
from scripts.generalist_strong_content import PUBLIC as TRAIN

DEST = OUT / "per-request-routing"
DESIGN = ROOT / "per-request-routing.md"
READERS = tuple(a for a in ARMS if a != "base")
RULES = ("retrieval", "length", "hash")


def shingles(tokens):
    return {tuple(tokens[i : i + 32]) for i in range(len(tokens) - 31)}


def material(tok, public):
    pin = read(PIN)
    report = read(TUTOR / "result.json")
    pairs = TUTOR / "disagreements.json"
    if (
        digest(TRAIN) != pin["sha256"]
        or digest(pairs) != report["material"]
        or report["design"] != pin["design"]
        or report["inputs"]
        != {
            str(path): digest(path)
            for arm in (LARGE, "preference-12031-2048-q8")
            for path in batches(arm, "strong-content-training", "native-direct")
        }
    ):
        raise ValueError("Training proposals changed")
    training = read(TRAIN)
    if len(training) != 512 or len({r["group"] for r in training}) != 512:
        raise ValueError("Unexpected training pool")
    benefits = {
        r["id"]: int(r["teacher_verdict"] is True) - int(r["student_verdict"] is True)
        for r in read(pairs)
    }
    if not set(benefits) <= {r["id"] for r in training} or 0 in benefits.values():
        raise ValueError("Invalid disagreement")
    held_groups = {r["group"] for r in read(COHORT)}
    held_tokens = set().union(
        *(shingles(tok.encode(r["prompt"], add_special_tokens=False)) for r in public)
    )
    entries, excluded = [], {}
    for row in training:
        suffix = "\n\n" + STYLE[row["family"]]
        if not row["prompt"].endswith(suffix):
            raise ValueError("Changed training-only directive")
        text = row["prompt"].removesuffix(suffix)
        tokens = tok.encode(text, add_special_tokens=False)
        reason = (
            "group"
            if row["group"] in held_groups
            else "32 tokens"
            if shingles(tokens) & held_tokens
            else None
        )
        if reason:
            excluded[row["id"]] = reason
        else:
            entries.append((row["id"], text, benefits.get(row["id"], 0), len(tokens)))
    return entries, excluded, report["seconds"]


def build_index(entries, revision):
    path = DATA / ("per-request-route-" + revision[:16] + ".sqlite")
    start = time.perf_counter()
    with TemporaryDirectory(dir=DATA) as folder:
        tmp = Path(folder) / "index.sqlite"
        db = sqlite3.connect(tmp)
        try:
            with db:
                db.execute("CREATE VIRTUAL TABLE passage USING fts5(text)")
                db.execute("CREATE TABLE edition(revision TEXT PRIMARY KEY)")
                db.execute("INSERT INTO edition VALUES (?)", (revision,))
                db.execute(
                    "CREATE TABLE outcome(id INTEGER PRIMARY KEY, source TEXT UNIQUE, benefit INTEGER, tokens INTEGER)"
                )
                for i, (source, prompt, benefit, tokens) in enumerate(entries, 1):
                    db.execute(
                        "INSERT INTO passage(rowid,text) VALUES (?,?)", (i, prompt)
                    )
                    db.execute(
                        "INSERT INTO outcome VALUES (?,?,?,?)",
                        (i, source, benefit, tokens),
                    )
        finally:
            db.close()
        if path.exists():
            if digest(tmp) != digest(path):
                raise ValueError("Existing index differs")
        else:
            tmp.replace(path)
    return path, time.perf_counter() - start


def enrollment():
    tok = load(local_snapshot())
    public = read(PUBLIC)
    if [r["id"] for r in public] != [r["id"] for r in read(COHORT)] or len(
        public
    ) != 224:
        raise ValueError("Unexpected public queue")
    entries, excluded, teacher_cost = material(tok, public)
    design = digest(DESIGN)
    revision = hashlib.sha256(
        (
            design
            + digest(TRAIN)
            + digest(PUBLIC)
            + digest(TUTOR / "disagreements.json")
        ).encode()
    ).hexdigest()
    path, built = build_index(entries, revision)
    started = time.perf_counter()
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        outcomes = {i: (s, y, n) for i, s, y, n in db.execute("SELECT * FROM outcome")}
    finally:
        db.close()
    retrieval = {}
    for row in public:
        query = " ".join(row["prompt"].split()[-96:])
        hits = [outcomes[r["passage"]] for r in lookup(path, revision, query, limit=16)]
        retrieval[row["id"]] = {
            "estimate": sum(y for _, y, _ in hits) / len(hits) if hits else 0.0,
            "neighbors": [s for s, _, _ in hits],
            "tokens": sum(n for _, _, n in hits),
        }
    lookup_time = time.perf_counter() - started
    plans, small_inputs = {}, {}
    for arm in READERS:
        records = []
        for p in sorted((FIRST / arm).glob("*.json")):
            small_inputs[str(p)] = digest(p)
            records.extend(read(p)["rows"])
        if [r["id"] for r in records] != [r["id"] for r in public]:
            raise ValueError("Different first-pass requests")
        scores = []
        for i, (r, q) in enumerate(zip(records, public, strict=True)):
            _, ready = proposed(r["visible"], r["capped"])
            size = len(r["ids"])
            scores.append(
                {
                    "id": r["id"],
                    "retrieval": (ready, -retrieval[r["id"]]["estimate"], -size, i),
                    "length": (-size, i),
                    "hash": (hashlib.sha256(q["prompt"].encode()).hexdigest(), i),
                }
            )
        plans[arm] = {
            k: [r["id"] for r in sorted(scores, key=lambda v: v[k])[:56]] for k in RULES
        }
    choice = {
        "design": design,
        "cohort": digest(PUBLIC),
        "small_batches": small_inputs,
        "training": digest(TRAIN),
        "verified_training": digest(TUTOR / "result.json"),
        "lookup": retrieval,
        "plans": plans,
        "excluded": excluded,
        "training_benefits": dict(Counter(str(r[2]) for r in entries)),
        "index": {
            "sha256": digest(path),
            "bytes": path.stat().st_size,
            "path": str(path),
            "sqlite": sqlite3.sqlite_version,
        },
        "training_acquisition_seconds": teacher_cost,
    }
    output = DEST / "selection.json"
    if output.exists() and read(output) != choice:
        raise ValueError("The frozen dispatch changed")
    save(output, choice)
    save(
        DEST / "index-costs.json",
        {
            "build_seconds": built,
            "lookup_seconds": lookup_time,
            "retrieved_tokens": sum(v["tokens"] for v in retrieval.values()),
        },
    )
    print("Indexed", len(entries), "training sources", path.stat().st_size, "bytes")


def score():
    path = DEST / "selection.json"
    chosen = read(path)
    if chosen["design"] != digest(DESIGN) or chosen["cohort"] != digest(PUBLIC):
        raise ValueError("Enrollment differs")
    if chosen["small_batches"] != {
        str(p): digest(p)
        for arm in READERS
        for p in sorted((FIRST / arm).glob("*.json"))
    }:
        raise ValueError("First-pass generations changed after selection")
    large, base = flags(LARGE, "native-direct"), flags(BASE, LONG)
    batch_paths = batches(LARGE, "development", "native-direct")
    ready = {
        r["id"]
        for p in batch_paths
        for r in read(p)["rows"]
        if proposed(r["visible"], r["capped"])[1]
    }
    results = {}
    for a in READERS:
        small = flags(a, LONG)
        if (
            large.keys() != small.keys()
            or base.keys() != small.keys()
            or len(small) != 224
        ):
            raise ValueError("Different reader cohorts")
        rules = {}
        for rule, sent in chosen["plans"][a].items():
            used = set(sent) & ready
            if len(set(sent)) != 56 or not set(sent) <= small.keys():
                raise ValueError("Incorrect quota")
            picked = {k: large[k] if k in used else v for k, v in small.items()}
            effects = {
                name: {
                    m: paired_sources([(picked, control)], m)
                    for m in ("content", "exact", "finished_content")
                }
                for name, control in (("first", small), ("base_q8", base))
            }
            delta = effects["base_q8"]["content"]
            rules[rule] = {
                "used_larger": sorted(used),
                "effects": effects,
                "sent_first_correct": sum(small[k]["content"] for k in sent),
                "sent_no_improvement": 56 - effects["first"]["content"]["rescues"],
                "missed_usable_rescues": sum(
                    k in ready
                    and k not in sent
                    and large[k]["content"]
                    and not v["content"]
                    for k, v in small.items()
                ),
                "eligible": delta["material"]
                and all(f["gain"] >= 0 for f in delta["families"].values()),
            }
        original = sum(r["content"] for r in small.values())
        available = sum(
            k in ready and large[k]["content"] and not v["content"]
            for k, v in small.items()
        )
        results[a] = {
            "first": original,
            "oracle_usable_quota": original + min(56, available),
            "rules": rules,
        }
    qualify = next(
        (k for k in RULES if all(r["rules"][k]["eligible"] for r in results.values())),
        None,
    )
    save(
        DEST / "result.json",
        {
            "selection": digest(path),
            "larger": {str(p): digest(p) for p in batch_paths},
            "arms": results,
            "live_rule": qualify,
            "scope": "Real archived outputs on an open panel. Individual regrouping and end-to-end price require native measurement. The usable oracle may choose with knowledge of correctness.",
        },
    )
    for a, r in results.items():
        print(
            a,
            {
                k: v["effects"]["first"]["content"]["candidate"]
                for k, v in r["rules"].items()
            },
            "oracle",
            r["oracle_usable_quota"],
        )
    print("Selected for live price", qualify)


def rebuild():
    import subprocess

    from scripts.generalist_rehearsal_rebuild import scoring_tree

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    inputs = [
        Path("scripts"),
        Path("loopqwen"),
        Path("experiments"),
        Path("research/experiments"),
        ROOT,
        TUTOR / "result.json",
        TUTOR / "disagreements.json",
        OUT / "generation/strong-content-training/native-direct/batch-8",
        OUT / "generation/development/native-direct/batch-8" / LARGE,
        *(FIRST / arm for arm in (*READERS, BASE)),
    ]
    with scoring_tree(commit, inputs, (COHORT, PUBLIC, TRAIN), ifeval=True) as (
        clean,
        run,
    ):
        run("individual_route", "enroll")
        for arm in (*READERS, BASE, LARGE):
            protocol = "native-direct" if arm == LARGE else LONG
            if arm != LARGE:
                run("calculator_results", "ordinary-long", "--arm", arm)
            run("score", arm, "development", "--protocol", protocol)
            run("content", arm, "development", "--protocol", protocol)
        run("individual_route", "score")
        checks = {}
        for name in ("selection.json", "result.json"):
            path = DEST / name
            if digest(clean / path) != digest(path):
                raise ValueError(f"Clean reconstruction differs for {path}")
            checks[name] = digest(path)
        index = Path(read(DEST / "selection.json")["index"]["path"])
        if digest(clean / index) != digest(index):
            raise ValueError("Clean lexical index bytes differ")
        checks[str(index)] = digest(index)
    save(
        DEST / "clean.json",
        {
            "source_commit": commit,
            "verified": checks,
            "scope": "Fresh source archive, separately rebuilt lexical index, table scores, instruction checks, source joins, dispatches and outcomes. The local public cohort, training prompts, Base tokenizer and instruction grading environment were supplied offline.",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    stages = {"enroll": enrollment, "score": score, "rebuild": rebuild}
    p.add_argument("stage", choices=tuple(stages))
    stages[p.parse_args().stage]()
