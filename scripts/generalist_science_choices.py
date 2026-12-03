"""Resolve whole, visible QASC training choices against the publisher's actual options."""

import argparse
import json
import re
import tarfile
from collections import Counter

from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, EXT, OUT, ROOT
from scripts.generalist_mine import judgment
from scripts.generalist_seed_proposals import ARMS, PROTOCOL, SPLIT


def norm(text):
    return " ".join(text.strip().removesuffix(".").casefold().split())


def choice(text, choices):
    reply = text.strip()
    if reply.lower().startswith("answer:"):
        reply = reply[len("answer:") :].strip()
    options = {x["label"]: norm(x["text"]) for x in choices}
    bare = re.fullmatch(r"\(?([A-H])\)?[.]?", reply)
    if bare:
        return bare[1] if bare[1] in options else None
    marked = re.fullmatch(r"(?:\(([A-H])\)|([A-H])[).:])\s+(.+)", reply)
    if marked:
        key = marked[1] or marked[2]
        return key if norm(marked[3]) == options.get(key) else None
    matches = [k for k, v in options.items() if norm(reply) == v]
    return matches[0] if len(matches) == 1 else None


def audit(arm):
    path = EXT / "qasc/qasc_dataset.tar.gz"
    if digest(path) != read(ROOT / "distill-data.json")["sources"][str(path)]:
        raise ValueError("QASC training archive changed")
    with tarfile.open(path) as archive:
        native = {
            r["id"]: r
            for r in map(json.loads, archive.extractfile("QASC_Dataset/train.jsonl"))
        }
    dataset = DATA / (SPLIT + ".json")
    if digest(dataset) != read(ROOT / (SPLIT + ".json"))["sha256"]:
        raise ValueError("Cohort changed")
    items = read(dataset)
    raw = []
    inputs = {}
    for p in sorted(
        (OUT / "generation" / SPLIT / PROTOCOL / "batch-8" / arm).glob("*.json")
    ):
        batch = read(p)
        if batch["identity"]["cohort"] != digest(dataset):
            raise ValueError(p)
        raw.extend(batch["rows"])
        inputs[str(p)] = digest(p)
    if [r["id"] for r in raw] != [r["id"] for r in items]:
        raise ValueError("Expected the full ordered training acquisition")
    outcomes = []
    counts = Counter()
    for item, r in zip(items, raw, strict=True):
        if item["family"] != "explained-science":
            continue
        pub = native[item["group"]]
        if (
            pub["answerKey"] != item["gold"]
            or (pub["formatted_question"] + "\nSelect the best option.").strip()
            != item["prompt"].strip()
        ):
            raise ValueError(item["id"])
        eligible = r["closed_thought"] and not r["capped"] and bool(r["visible"])
        baseline = (
            judgment(item["family"], r["visible"], item["gold"]) if eligible else None
        )
        label = choice(r["visible"], pub["question"]["choices"]) if eligible else None
        verdict = None if label is None else label == item["gold"]
        if baseline is not None and verdict != baseline:
            raise ValueError("Literal original grade changed")
        tag = (
            "unresolved"
            if verdict is None
            else "matches_key"
            if verdict
            else "differs_from_key"
        )
        if baseline is None and verdict is not None:
            counts["new_" + tag] += 1
        counts[tag] += 1
        outcomes.append(
            {
                "id": item["id"],
                "source_id": item["group"],
                "choice": label,
                "key": item["gold"],
                "strict": baseline,
                "whole_option": verdict,
            }
        )
    if len(outcomes) != 256:
        raise ValueError("Missing science sources")
    save(
        OUT / "science-training-choices" / (arm + ".json"),
        {
            "arm": arm,
            "qasc_train_archive": digest(path),
            "cohort": digest(dataset),
            "inputs": inputs,
            "counts": counts,
            "outcomes": outcomes,
            "scope": "Post-hoc training-only sensitivity. Whole option text must be unique and a supplied letter must agree with its text. Publisher-key agreement is not a claim that other options are scientifically false. The frozen pair verifier and its training gate remain unchanged.",
        },
    )
    print(arm, counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arm", choices=ARMS)
    audit(cli.parse_args().arm)
