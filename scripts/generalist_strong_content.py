"""Enroll and verify real training proposals from the practical teacher and its student."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from mlx_lm.tokenizer_utils import load

from loopqwen.generalist_cli import prompt_ids
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_material import DATA, OUT, ROOT, fingerprint, lines
from scripts.generalist_mine import FAMILIES, judgment

SPLIT = "strong-content-training"
DESIGN = ROOT / "strong-content.md"
PIN = ROOT / (SPLIT + ".json")
PUBLIC = DATA / (SPLIT + ".json")
KEY = DATA / (SPLIT + "-keys.json")
FOLDER = OUT / "strong-content"
ARMS = ("preference-12031-2048-q8", "strong-q4")
BUDGET = ("generalist-strong-teaching-proposals", 1600)
STYLE = {
    "checked-report": "Give only the final number. Include its printed scale (percent, thousand, million or billion) when applicable.",
    "checked-math": "Give only the final number, without an explanation or a unit name.",
    "explained-science": "Give only the letter of the correct option.",
    "grounded-inference": "Give only one label: true, false, or uncertain.",
}


def enroll():
    sources = DATA / "seed-proposals.json"
    pairs = DATA / "verified-seed-pairs.json"
    rev = DATA / "verified-revision.jsonl"
    calc = DATA / "calculator-learning.jsonl"
    specs = {
        sources: read(ROOT / "seed-proposals.json")["sha256"],
        pairs: read(OUT / "seed-proposals.json")["data_sha256"],
        rev: read(ROOT / "verified-revision-data.json")["sha256"],
        calc: read(ROOT / "calculator-learning.json")["training"],
    }
    if any(digest(p) != v for p, v in specs.items()):
        raise ValueError("Training enrollment differs")
    taken = {r["group"] for r in read(pairs)}
    taken.update(str(r["source_id"]) for r in lines(rev))
    taken.update(str(r["id"]) for r in lines(calc))
    tok = load(local_snapshot())
    counts = Counter()
    rows = []
    keys = {}
    token_rows = []
    for r in sorted(
        read(sources), key=lambda v: fingerprint("strong-teacher-9301/" + v["id"])
    ):
        family = r["family"]
        if r["group"] in taken or counts[family] >= 128:
            continue
        if judgment(family, r["gold"], r["gold"]) is not True:
            continue
        text = r["prompt"] + "\n\n" + STYLE[family]
        key = SPLIT + "/" + r["id"].split("/", 1)[1]
        if key in keys:
            raise ValueError("Training request collision")
        ids = prompt_ids(tok, text, True)
        token_rows.append(ids)
        rows.append(
            {
                "id": key,
                "group": r["group"],
                "family": family,
                "prompt": text,
                "cap": 128,
            }
        )
        keys[key] = {
            "family": family,
            "gold": r["gold"],
            "source": r["id"],
            "group": r["group"],
        }
        counts[family] += 1
        taken.add(r["group"])
    if counts != Counter({f: 128 for f in FAMILIES}) or len(rows) != 512:
        raise ValueError(counts)
    teacher_tokenizer = load(Path("data/research_external/cross-view-teacher"))
    for row, ids in zip(rows, token_rows, strict=True):
        if prompt_ids(teacher_tokenizer, row["prompt"], True) != ids:
            raise ValueError("Teacher and student receive different token IDs")
    save(PUBLIC, rows)
    save(KEY, keys)
    save(
        PIN,
        {
            "sha256": digest(PUBLIC),
            "keys_sha256": digest(KEY),
            "design": digest(DESIGN),
            "inputs": {str(k): v for k, v in specs.items()},
            "counts": counts,
            "direct_prompt_ids_sha256": hashlib.sha256(
                json.dumps(token_rows, separators=(",", ":")).encode()
            ).hexdigest(),
            "tokens": sum(map(len, token_rows)),
            "readers": {
                ARMS[0]: digest(
                    Path("adapters/generalist/preference-12031-2048.safetensors")
                ),
                ARMS[1]: read(Path("docs/measurements/procedure/strong-storage.json"))[
                    "upstream"
                ]["sha256"],
            },
        },
    )
    print(counts, digest(PUBLIC))


def evaluate():
    from scripts.generalist_campaign import commands

    run, _ = commands(
        Path("outputs/generalist-strong-content"), FOLDER / "commands.json"
    )
    failures = {}
    for arm in ARMS:
        try:
            run("evaluate", arm, SPLIT, "--protocol", "native-direct")
        except RuntimeError as exc:
            failures[arm] = str(exc)
    if failures:
        save(FOLDER / "incomplete.json", failures)
        raise RuntimeError(failures)
    verify()


def verify():
    pin = read(PIN)
    if (
        digest(KEY) != pin["keys_sha256"]
        or digest(PUBLIC) != pin["sha256"]
        or digest(DESIGN) != pin["design"]
    ):
        raise ValueError("Changed training cohort or decision")
    keys = read(KEY)
    rows = read(PUBLIC)
    arm_results = []
    durations = {}
    input_hashes = {}
    for arm in ARMS:
        records = []
        seconds = 0.0
        folder = OUT / "generation" / SPLIT / "native-direct/batch-8" / arm
        for f in sorted(folder.glob("*.json")):
            batch = read(f)
            ident = batch["identity"]
            if ident != {
                "model": pin["readers"][arm],
                "quantization": "int4/g64" if arm == "strong-q4" else "int8/g64",
                "cohort": pin["sha256"],
                "protocol": "native-direct",
                "width": 8,
                "stops": [248044, 248046],
                "design": pin["design"],
                "prompt_ids_sha256": pin["direct_prompt_ids_sha256"],
            }:
                raise ValueError("Teacher inputs differ")
            records.extend(batch["rows"])
            seconds += batch["batch_seconds"]
            input_hashes[str(f)] = digest(f)
        if [r["id"] for r in rows] != [r["id"] for r in records]:
            raise ValueError("Incomplete teaching outputs")
        durations[arm] = seconds
        arm_results.append(records)
    counts = {a: Counter() for a in ARMS}
    by_family = {f: Counter() for f in FAMILIES}
    kept = []
    for q, student, teacher in zip(rows, *arm_results, strict=True):
        key = keys[q["id"]]
        f = q["family"]
        votes = []
        for name, r in zip(ARMS, (student, teacher), strict=True):
            v = judgment(f, r["visible"], key["gold"]) if not r["capped"] else None
            counts[name][
                "capped"
                if r["capped"]
                else {
                    True: "verified_correct",
                    False: "verified_wrong",
                    None: "ambiguous",
                }[v]
            ] += 1
            votes.append(v)
        s, t = votes
        delta = int(t is True) - int(s is True)
        by_family[f][delta] += 1
        if delta:
            kept.append(
                {
                    "id": q["id"],
                    "group": q["group"],
                    "family": f,
                    "gold": key["gold"],
                    "prompt": q["prompt"],
                    "student": student["visible"],
                    "teacher": teacher["visible"],
                    "student_verdict": s,
                    "teacher_verdict": t,
                    "student_capped": student["capped"],
                    "teacher_capped": teacher["capped"],
                }
            )
    rng = np.random.default_rng(9301)
    draws = []
    means = []
    for f in FAMILIES:
        d = np.array(list(by_family[f].elements()))
        if len(d) != 128:
            raise ValueError("Unbalanced source strata")
        means.append(d.mean())
        draws.append(rng.choice(d, (12000, len(d))).mean(1))
    ci = np.quantile(np.mean(draws, axis=0), [0.025, 0.975]).tolist()
    gain = float(np.mean(means))
    enough = (
        sum(v[1] for v in by_family.values()) >= 32
        and sum(v[1] > 0 for v in by_family.values()) >= 3
    )
    save(FOLDER / "disagreements.json", kept)
    save(
        FOLDER / "result.json",
        {
            "design": digest(DESIGN),
            "inputs": input_hashes,
            "counts": counts,
            "family_differences": {
                f: {"rescues": c[1], "spoils": c[-1], "equal": c[0]}
                for f, c in by_family.items()
            },
            "gain": gain,
            "interval": ci,
            "eligible_for_matched_fit": gain >= 0.05 and ci[0] > 0 and enough,
            "seconds": durations,
            "material": digest(FOLDER / "disagreements.json"),
        },
    )
    print(counts, gain, ci)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("enroll", "run", "verify"))
    {"enroll": enroll, "run": evaluate, "verify": verify}[cli.parse_args().action]()
