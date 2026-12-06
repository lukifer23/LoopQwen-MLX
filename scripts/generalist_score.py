"""Grade completed deliveries, retain protocol-sensitive diagnostics and pair by source."""

import argparse
import json
import math
import re
import subprocess

import numpy as np
from loopqwen.io import read, save
from scripts.generalist_material import DATA, OUT


def norm(s):
    return " ".join(
        re.sub(r"\b(a|an|the)\b", " ", re.sub(r"[^\w\s]", " ", s.casefold())).split()
    )


def numeric(s):
    nums = re.findall(r"(?<!\w)[−+-]?\d[\d,]*(?:\.\d+)?", s)
    return float(nums[-1].replace(",", "").replace("−", "-")) if nums else None


def grade(g, answer):
    expected = g["gold"]
    if not answer.strip():
        return False
    if g["grader"] == "number":
        value = numeric(answer)
        gold = numeric(expected[0])
        return (
            value is not None
            and gold is not None
            and math.isclose(value, gold, abs_tol=1e-6, rel_tol=5e-5)
        )
    if g["grader"] == "choice":
        match = re.match(
            r"(?i)^(?:(?:the (?:correct |best )?(?:answer|option)(?: is)?|answer)\s*[:=]?\s*)?[\[(]?([A-H])(?:[)\].:,]|\s*$)",
            answer.strip("* \n"),
            re.I,
        )
        return bool(match and match[1].upper() == expected[0]) or norm(answer) == norm(
            expected[1]
        )
    if g["grader"] == "label":
        labels = set(re.findall(r"\b(true|false|uncertain)\b", answer.lower()))
        return labels == {expected[0].lower()}
    if g["grader"] == "span":
        return any(norm(answer) == norm(ref) for ref in expected)
    raise ValueError(g["grader"])


def instruction_flags(instructions):
    cmd = ["data/standard-five/env/bin/python"]
    proc = subprocess.run(
        cmd + ["scripts/generalist_ifeval.py"],
        input=json.dumps(instructions),
        capture_output=True,
        text=True,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def grade_batches(source, files):
    """Grade exactly the ordered source IDs supplied by the caller."""
    records = []
    cost = 0.0
    tokens = 0
    instructions = []
    for p in files:
        batch = read(p)
        cost += batch["batch_seconds"]
        for r in batch["rows"]:
            g = source[r["id"]]
            tokens += len(r["ids"])
            v = r["visible"]
            # Lenient diagnostic exposes output that could be recovered without a closed thinking turn.
            fallback = v or r["text"].split("<|im_start|>", 1)[0].strip()
            record = dict(
                id=r["id"],
                family=r["family"],
                group=g["group"],
                capped=r["capped"],
                delivered=bool(v),
                tokens=len(r["ids"]),
            )
            if g["grader"] == "ifeval":
                instructions.extend(
                    [dict(gold=g["gold"], answer=x) for x in (v, fallback)]
                )
            else:
                record.update(
                    primary=grade(g, v) and not r["capped"], lenient=grade(g, fallback)
                )
            records.append(record)
    if [r["id"] for r in records] != list(source):
        raise ValueError(f"incomplete or misordered panel {len(records)}/{len(source)}")
    if instructions:
        flags = iter(instruction_flags(instructions))
        for r in records:
            if r["family"] == "instruction-following":
                flag = next(flags)
                r.update(
                    primary=flag and not r["capped"],
                    lenient=next(flags),
                    strict_checker=flag,
                )
    families = {}
    for name in sorted({r["family"] for r in records}):
        xs = [r for r in records if r["family"] == name]
        families[name] = dict(
            n=len(xs),
            correct=sum(r["primary"] for r in xs),
            lenient=sum(r["lenient"] for r in xs),
            capped=sum(r["capped"] for r in xs),
            delivered=sum(r["delivered"] for r in xs),
        )
    summary = dict(
        families=families,
        macro=np.mean([x["correct"] / x["n"] for x in families.values()]).item(),
        seconds=cost,
        tokens=tokens,
        jobs_per_minute=60 * sum(r["primary"] for r in records) / cost,
    )
    return summary, records


def score(arm, split, width=8, protocol="thinking"):
    source = {r["id"]: r for r in read(DATA / (split + ".json"))}
    folder = OUT / "generation" / split / protocol / f"batch-{width}" / arm
    summary, records = grade_batches(source, sorted(folder.glob("*.json")))
    save(
        OUT / "scores" / split / protocol / f"batch-{width}" / (arm + ".json"),
        dict(**summary, rows=records),
    )
    print(arm, split, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("split")
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--protocol", default="thinking")
    score(**vars(p.parse_args()))
