"""Measure the public CLI calculator contract at fixed user text, weights and direct decoding."""

import argparse
from pathlib import Path

from mlx_lm.tokenizer_utils import load

from loopqwen.generalist_cli import CALCULATOR_INSTRUCTIONS, prompt_ids
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_calculator_results import paired
from scripts.generalist_campaign import commands
from scripts.generalist_publisher_prompt_cross import fingerprint
from scripts.generalist_publisher_service import (
    DATA,
    OUT,
    PANEL,
    PARENT,
    ROOT,
    SCALAR,
    TRANSFER,
    score,
)

SPLIT = "publisher-calculator-contract"
DESIGN = ROOT / (SPLIT + ".md")
PIN = DESIGN.with_suffix(".json")
PUBLIC = DATA / (SPLIT + ".json")
ARMS = ("base", PARENT, "strong-q4")
LIMIT = ("generalist-publisher-calculator-contract", 320)


def enroll():
    prev = ROOT / (SCALAR + ".json")
    prior = read(prev)
    path = DATA / (SCALAR + ".json")
    if digest(path) != prior["sha256"]:
        raise ValueError("Different common scalar requests")
    rows = read(path)
    tok = load(local_snapshot())
    for r in rows:
        r["prompt_ids"] = prompt_ids(tok, r["prompt"], True, describe_calculator=True)
    save(PUBLIC, rows)
    save(
        PIN,
        {
            **prior,
            "sha256": digest(PUBLIC),
            "design": digest(DESIGN),
            "previous": digest(prev),
            "system_message": CALCULATOR_INSTRUCTIONS,
            "direct_prompt_ids_sha256": fingerprint([r["prompt_ids"] for r in rows]),
        },
    )


def report():
    pin = read(PIN)
    previous = read(OUT / SCALAR / "result.json")
    if (
        pin["sha256"] != digest(PUBLIC)
        or pin["design"] != digest(DESIGN)
        or previous["enrollment"] != pin["previous"]
    ):
        raise ValueError("Different contract or comparator")
    gold = {
        f"{w['id']}/{f['edition']}/{f['query']}": f["gold"]
        for p in (PANEL, TRANSFER)
        for w in read(p)["worlds"]
        for f in w["forks"]
    }
    arms = {}
    for arm in ARMS:
        r = score(
            arm,
            pin,
            read(PUBLIC),
            gold,
            service_split=SPLIT,
            service_protocol="native-direct",
            count_actions=True,
        )
        r["change"] = {
            k: paired(v, previous["arms"][arm]["complete"][k])
            for k, v in r["complete"].items()
        }
        r["direct_gain"] = all(
            v["gain"] >= 0.05 and v["interval"][0] > 0 for v in r["change"].values()
        )
        arms[arm] = r
    primary = arms[PARENT]
    ref = read(OUT / "publisher-prompt-cross/result.json")["conditions"][
        "original/thinking"
    ]["counts"]

    def seconds(counts):
        return sum(
            v["native_seconds"] + v["cpu_delivery_seconds"] for v in counts.values()
        )

    service_pass = sum(
        v["complete"] for v in primary["counts"].values()
    ) >= 24 and seconds(primary["counts"]) <= 0.9 * seconds(ref)
    save(
        OUT / SPLIT / "result.json",
        {"enrollment": digest(PIN), "arms": arms, "trained_service_pass": service_pass},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("enroll", "run", "report"))
    phase = p.parse_args().phase
    if phase == "enroll":
        enroll()
    elif phase == "run":
        run, _ = commands(
            Path("outputs/generalist-filing"), OUT / SPLIT / "commands.json"
        )
        for a in ARMS:
            run("evaluate", a, SPLIT, "--protocol", "native-direct")
        report()
    else:
        report()
