"""Compare installed-weight instruction models and trained readers on identical publisher batches."""

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from mlx_lm.tokenizer_utils import load

from loopqwen.generalist_calculator import deliver
from loopqwen.generalist_cli import prompt_ids
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_anchor_delivery import last_ordinary
from scripts.generalist_calculator_data import PANEL
from scripts.generalist_calculator_results import correct, numeric, paired
from scripts.generalist_calculator_transfer import TRANSFER
from scripts.generalist_campaign import commands
from scripts.generalist_exhibit_revision_errors import located_numbers
from scripts.generalist_filing_campaign import ARMS, PARENT
from scripts.generalist_material import DATA, OUT, ROOT

SPLIT = "publisher-service"
DESIGN = ROOT / (SPLIT + ".md")
PIN = DESIGN.with_suffix(".json")
PUBLIC = DATA / (SPLIT + ".json")
PRACTICAL = ("instruct-q4", "strong-q4")
LIMIT = ("generalist-publisher-service", 800)
SCALAR = "publisher-scalar-service"
SCALAR_ARMS = ("base", PARENT, *PRACTICAL)
SCALAR_LIMIT = ("generalist-publisher-scalar-service", 650)


def enroll():
    selected, manifest, sources = [], [], {}
    tokenizer = load(local_snapshot())
    for split in ("calculator-exhibits", "calculator-tatqa"):
        path = DATA / (split + ".json")
        sources[split] = digest(path)
        if sources[split] != read(ROOT / (split + ".json"))["sha256"]:
            raise ValueError(path)
        rows = read(path)
        chunks = []
        for start in range(0, len(rows), 8):
            group = rows[start : start + 8]
            if sorted(Counter(r["group"] for r in group).values()) != [4, 4]:
                raise ValueError("A native batch cuts across a source job")
            key = hashlib.sha256("\n".join(r["id"] for r in group).encode()).hexdigest()
            chunks.append((key, start))
        for start in sorted(i for _, i in sorted(chunks)[:8]):
            manifest.append({"split": split, "start": start})
            selected.extend(
                {
                    k: r[k]
                    for k in ("id", "group", "family", "prompt", "prompt_ids", "cap")
                }
                for r in rows[start : start + 8]
            )
    if len({r["id"] for r in selected}) != 128 or {r["cap"] for r in selected} != {192}:
        raise ValueError("Changed representative panel")
    native = [prompt_ids(tokenizer, r["prompt"], True) for r in selected]
    direct = hashlib.sha256(
        json.dumps(native, separators=(",", ":")).encode()
    ).hexdigest()
    save(PUBLIC, selected)
    save(
        PIN,
        {
            "sha256": digest(PUBLIC),
            "direct_prompt_ids_sha256": direct,
            "inputs": sources,
            "design": digest(DESIGN),
            "batches": manifest,
            "worlds": {str(p): digest(p) for p in (PANEL, TRANSFER)},
        },
    )


def enroll_scalar():
    previous = read(PIN)
    if digest(PUBLIC) != previous["sha256"]:
        raise ValueError("Changed original representative sample")
    rows = read(PUBLIC)
    tokenizer = load(local_snapshot())
    suffix = "\n\nReturn only one number in the requested units, without steps, words, or Markdown."
    for row in rows:
        row["prompt"] += suffix
        row["prompt_ids"] = prompt_ids(tokenizer, row["prompt"], True)
    path = DATA / (SCALAR + ".json")
    save(path, rows)
    save(
        ROOT / (SCALAR + ".json"),
        {
            **previous,
            "prior_enrollment": digest(PIN),
            "design": digest(ROOT / (SCALAR + ".md")),
            "sha256": digest(path),
            "suffix": suffix,
            "direct_prompt_ids_sha256": hashlib.sha256(
                json.dumps(
                    [r["prompt_ids"] for r in rows], separators=(",", ":")
                ).encode()
            ).hexdigest(),
        },
    )


def score(
    arm,
    pin,
    rows,
    gold,
    scalar=False,
    *,
    service_protocol=None,
    count_actions=False,
    service_split=None,
):
    figures, outcomes, generous, records, sources = {}, {}, {}, [], {}
    loads = {}
    last_matches = defaultdict(lambda: defaultdict(list))
    for i, batch in enumerate(pin["batches"]):
        split = batch["split"]
        root = OUT / "generation"
        if arm in PRACTICAL or scalar or service_protocol:
            path = (
                root
                / (service_split or (SCALAR if scalar else SPLIT))
                / (service_protocol or "native-direct")
                / "batch-8"
                / arm
                / f"{8 * i:04d}.json"
            )
            cohort = pin["sha256"]
        else:
            path = (
                root / split / "thinking/batch-8" / arm / f"{batch['start']:04d}.json"
            )
            cohort = pin["inputs"][split]
        pack = read(path)
        # The worker copies its one measured load duration into each batch receipt.
        loads.setdefault(
            pack["load_seconds"], pack.get("weight_restore_or_verification_seconds")
        )
        sources[str(path)] = digest(path)
        if pack["identity"]["cohort"] != cohort:
            raise ValueError(path)
        counts = figures.setdefault(split, Counter())
        counts["native_seconds"] += pack["batch_seconds"]
        for r, q in zip(pack["rows"], rows[8 * i : 8 * i + 8], strict=True):
            if (r["id"], r["group"]) != (q["id"], q["group"]):
                raise ValueError("Mismatched public request")
            begin = time.monotonic()
            action = deliver(r["visible"], finished=not r["capped"])
            counts["cpu_delivery_seconds"] += time.monotonic() - begin
            if count_actions:
                counts["calculator_actions"] += action["status"] == "executed"
                counts["invalid_actions"] += action["status"] == "invalid"
            key = q["id"]
            target = gold[key]
            affected = key.endswith("/0")
            finished = not r["capped"]
            hit = finished and correct(action["answer"], target, affected)
            literals = located_numbers(r["visible"])
            relaxed = hit or (
                finished
                and numeric(action["answer"]) is None
                and len(literals) == 1
                and correct(literals[0], target, affected)
            )
            unit = q["group"]
            last = last_ordinary(action)
            last_hit = hit or (
                finished and last is not None and correct(str(last), target, affected)
            )
            last_matches[split][unit].append(last_hit)
            outcomes.setdefault(split, defaultdict(list))[unit].append(hit)
            generous.setdefault(split, defaultdict(list))[unit].append(relaxed)
            counts["unfinished"] += r["capped"]
            counts["affected_correct" if affected else "stable_correct"] += hit
            records.append(
                {
                    "id": key,
                    "answer": action["answer"],
                    "gold": target,
                    "correct": hit,
                    "single_literal": relaxed,
                    "last_number_match": last_hit,
                }
            )
    complete = {}
    for split, groups in outcomes.items():
        if len(groups) != 16 or any(len(v) != 4 for v in groups.values()):
            raise ValueError("Missing complete jobs")
        complete[split] = {k: all(v) for k, v in groups.items()}
        figures[split]["complete"] = sum(complete[split].values())
        figures[split]["single_literal_complete"] = sum(
            all(v) for v in generous[split].values()
        )
        figures[split]["last_number_complete"] = sum(
            all(v) for v in last_matches[split].values()
        )
    return {
        "counts": figures,
        "complete": complete,
        "records": records,
        "batches": sources,
        "loads": [
            {
                "load_including_restore_seconds": total,
                "restore_or_verify_seconds": restore,
            }
            for total, restore in loads.items()
        ],
    }


def report(scalar=False):
    split = SCALAR if scalar else SPLIT
    pin_path = ROOT / (split + ".json")
    data_path = DATA / (split + ".json")
    pin = read(pin_path)
    if (
        digest(data_path) != pin["sha256"]
        or digest(ROOT / (split + ".md")) != pin["design"]
    ):
        raise ValueError("Different practical enrollment")
    rows = read(data_path)
    gold = {}
    for path in (PANEL, TRANSFER):
        if digest(path) != pin["worlds"][str(path)]:
            raise ValueError(path)
        for world in read(path)["worlds"]:
            for f in world["forks"]:
                gold[f"{world['id']}/{f['edition']}/{f['query']}"] = f["gold"]
    models = SCALAR_ARMS if scalar else ("base", PARENT, *ARMS, *PRACTICAL)
    results = {a: score(a, pin, rows, gold, scalar) for a in models}
    effects = {
        a: {
            p: {
                s: paired(r["complete"][s], results[p]["complete"][s])
                for s in r["complete"]
            }
            for p in PRACTICAL
        }
        for a, r in results.items()
        if a not in PRACTICAL
    }
    result = {"enrollment": digest(pin_path), "arms": results, "paired": effects}
    if scalar:
        orig = read(OUT / SPLIT / "result.json")
        if orig["enrollment"] != pin["prior_enrollment"]:
            raise ValueError("Original practical comparator differs")
        result["change_from_previous"] = {
            a: {
                s: paired(v, orig["arms"][a]["complete"][s])
                for s, v in r["complete"].items()
            }
            for a, r in results.items()
        }
    save(OUT / split / "result.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("enroll", "run", "report"))
    p.add_argument("--scalar", action="store_true")
    args = p.parse_args()
    phase = args.phase
    split = SCALAR if args.scalar else SPLIT
    if phase == "enroll":
        enroll_scalar() if args.scalar else enroll()
    elif phase == "run":
        run, _ = commands(
            Path("outputs/generalist-filing"), OUT / split / "commands.json"
        )
        for arm in SCALAR_ARMS if args.scalar else PRACTICAL:
            run("evaluate", arm, split, "--protocol", "native-direct")
        report(args.scalar)
    else:
        report(args.scalar)
