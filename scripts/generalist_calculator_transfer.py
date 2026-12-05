"""Enroll, run and score the shared models on the frozen second exhibit corpus."""

import argparse
from pathlib import Path

from mlx_lm.tokenizer_utils import load

from loopqwen.generalist_cli import prompt_ids
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_calculator_results import ACTORS, FOLDER, paired
from scripts.generalist_campaign import commands
from scripts.generalist_exhibit_transfer import TRANSFER
from scripts.generalist_material import DATA, ROOT

SPLIT = "calculator-tatqa"
PIN = ROOT / (SPLIT + ".json")
PUBLIC = DATA / (SPLIT + ".json")
DESIGN = ROOT / "calculator-transfer.md"
BUDGET = ("generalist-calculator-transfer", 1000)


def enroll():
    registered = read(ROOT / "exhibit-alignment-transfer.json")
    if digest(TRANSFER) != registered["worlds"]:
        raise ValueError("Transfer exhibits differ")
    tok = load(local_snapshot())
    requests = []
    for w in read(TRANSFER)["worlds"]:
        for f in w["forks"]:
            requests.append(
                {
                    "id": f"{w['id']}/{f['edition']}/{f['query']}",
                    "group": w["sampling_unit"],
                    "family": "stable-lookup" if f["query"] else "edited-calculation",
                    "prompt": f["prompt"],
                    "prompt_ids": prompt_ids(tok, f["prompt"], False),
                    "cap": 192,
                }
            )
    if len(requests) != 208 or len({r["id"] for r in requests}) != len(requests):
        raise ValueError("Incomplete native enrollment")
    save(PUBLIC, requests)
    save(
        PIN,
        {
            "sha256": digest(PUBLIC),
            "worlds": digest(TRANSFER),
            "design": digest(DESIGN),
            "requests": len(requests),
            "actors": ACTORS,
        },
    )
    print(
        len(requests),
        "requests",
        sum(len(r["prompt_ids"]) for r in requests),
        "public prompt tokens",
    )


def compare():
    reports = {}
    groups = read(FOLDER / "heading-alignment-transfer.json")["reports"][
        "eight_aligned"
    ]["groups"]
    retrieval = {r["sampling_unit"]: r["complete"] for r in groups}
    flags = read(ROOT / "exhibit-alignment-transfer.json")["question_flags"]
    kept = {r["sampling_unit"] for r in groups if r["id"] not in flags}
    for arm in ACTORS:
        path = FOLDER / SPLIT / (arm + ".json")
        if not path.is_file():
            continue
        r = read(path)
        if r["cohort"] != read(PIN)["worlds"]:
            raise ValueError("Wrong transfer cohort")
        reports[arm] = r
    diffs = {}
    for arm, r in reports.items():
        controls = {
            name: reports[name]["complete"]
            for name in ACTORS
            if name in reports and name != arm
        }
        controls.update(source_open=retrieval, before_execution=r["plain_complete"])
        diffs[arm] = {}
        for name, control in controls.items():
            a = r["complete"]
            effect = paired(a, control)
            diffs[arm][name] = {
                "all": effect,
                "source_review": paired(
                    {k: a[k] for k in kept}, {k: control[k] for k in kept}
                ),
                "material": effect["gain"] >= 0.05 and effect["interval"][0] > 0,
            }
    save(
        FOLDER / SPLIT / "comparison.json",
        {
            "design": digest(DESIGN),
            "counts": {a: sum(r["complete"].values()) for a, r in reports.items()},
            "missing": sorted(set(ACTORS) - reports.keys()),
            "comparisons": diffs,
        },
    )


def verified_delivery(arm):
    path = FOLDER / SPLIT / (arm + ".json")
    if not path.exists():
        return False
    scored = read(path)
    pin = read(PIN)
    public_ids = [r["id"] for r in read(PUBLIC)]
    if (
        scored["cohort"] != pin["worlds"]
        or digest(PUBLIC) != pin["sha256"]
        or [r["id"] for r in scored["rows"]] != public_ids
    ):
        raise ValueError("Transfer score belongs to another cohort")
    raw_ids = []
    for name, sha in sorted(scored["raw"].items()):
        batch = Path(name)
        if batch.parent.name != arm or digest(batch) != sha:
            raise ValueError("Frozen native transfer batch differs")
        card = read(batch)
        if card["identity"]["cohort"] != pin["sha256"]:
            raise ValueError("Native transfer request membership changed")
        raw_ids.extend(r["id"] for r in card["rows"])
    if raw_ids != public_ids:
        raise ValueError("Incomplete native transfer record")
    return True


def campaign():
    run, _ = commands(
        Path("outputs/generalist-calculator-transfer"), FOLDER / SPLIT / "commands.json"
    )
    errors = {}
    for arm in ACTORS:
        try:
            if not verified_delivery(arm):
                run("evaluate", arm, SPLIT)
                run("calculator_results", "transfer", "--arm", arm)
            run("exhibit_agreement", arm, "--transfer")
            run("exhibit_plan_effects", arm, "--transfer")
            run("exhibit_switches", arm, "--transfer")
        except RuntimeError as exc:
            errors[arm] = str(exc)
    compare()
    save(FOLDER / SPLIT / "disposition.json", {"errors": errors})
    # This independently enrolled, source-open work order uses the same four
    # releases. Its outcomes and worker charge stay separate from TAT-QA.
    try:
        run("installed_agreement", "--live")
    except RuntimeError as exc:
        errors["installed exhibit reader"] = str(exc)
    audio_errors = {}
    try:
        run("document_install", "--calculator")
    except RuntimeError as exc:
        audio_errors["installation"] = str(exc)
    if not audio_errors:
        for arm in ACTORS:
            try:
                run("audio_work_order", arm)
            except RuntimeError as exc:
                audio_errors[arm] = str(exc)
    save(FOLDER / "audio/disposition.json", {"errors": audio_errors})
    errors.update(audio_errors)
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("enroll", "run", "compare"))
    {"enroll": enroll, "run": campaign, "compare": compare}[p.parse_args().action]()
