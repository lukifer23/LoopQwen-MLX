"""Separate wording and thinking-mode effects on the installed positive reader's publisher jobs."""

import argparse
import hashlib
import json
from pathlib import Path

from mlx_lm.tokenizer_utils import load

from loopqwen.generalist_cli import prompt_ids
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_calculator_results import paired
from scripts.generalist_campaign import commands
from scripts.generalist_publisher_service import (
    DATA,
    OUT,
    PANEL,
    PARENT,
    ROOT,
    SCALAR,
    SPLIT,
    TRANSFER,
    score,
)

DESIGN = ROOT / "publisher-prompt-cross.md"
PIN = DESIGN.with_suffix(".json")
FOLDER = OUT / "publisher-prompt-cross"
LIMIT = ("generalist-publisher-prompt-cross", 95)


def fingerprint(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def enroll():
    tok = load(local_snapshot())
    hashes = {}
    for split, direct in ((SPLIT, True), (SCALAR, False)):
        path = DATA / (split + ".json")
        if digest(path) != read(ROOT / (split + ".json"))["sha256"]:
            raise ValueError("Different practical source selection")
        hashes[split] = fingerprint(
            [prompt_ids(tok, r["prompt"], direct) for r in read(path)]
        )
    save(
        PIN, {"design": digest(DESIGN), "arm": PARENT, "missing_prompt_tokens": hashes}
    )


def report():
    pin = read(PIN)
    if pin["design"] != digest(DESIGN):
        raise ValueError("Different prompt crossing")
    gold = {
        f"{w['id']}/{f['edition']}/{f['query']}": f["gold"]
        for p in (PANEL, TRANSFER)
        for w in read(p)["worlds"]
        for f in w["forks"]
    }
    reports = {}
    for split in (SPLIT, SCALAR):
        scalar = split == SCALAR
        enrollment = read(ROOT / (split + ".json"))
        if digest(DATA / (split + ".json")) != enrollment["sha256"]:
            raise ValueError("Different practical questions")
        for protocol in ("thinking", "native-direct"):
            name = ("scalar" if scalar else "original") + "/" + protocol
            archived = not scalar and protocol == "thinking"
            reports[name] = score(
                PARENT,
                enrollment,
                read(DATA / (split + ".json")),
                gold,
                scalar,
                service_protocol=None if archived else protocol,
                count_actions=True,
            )
    effects = {}
    for lhs, rhs in (
        ("original/thinking", "original/native-direct"),
        ("scalar/thinking", "scalar/native-direct"),
        ("scalar/thinking", "original/thinking"),
        ("scalar/native-direct", "original/native-direct"),
    ):
        effects[lhs + " versus " + rhs] = {
            s: paired(v, reports[rhs]["complete"][s])
            for s, v in reports[lhs]["complete"].items()
        }
    save(
        FOLDER / "result.json",
        {"enrollment": digest(PIN), "conditions": reports, "paired": effects},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("enroll", "run", "report"))
    phase = p.parse_args().phase
    if phase == "enroll":
        enroll()
    elif phase == "run":
        run, _ = commands(Path("outputs/generalist-filing"), FOLDER / "commands.json")
        run("evaluate", PARENT, SPLIT, "--protocol", "native-direct")
        run("evaluate", PARENT, SCALAR, "--protocol", "thinking")
        report()
    else:
        report()
