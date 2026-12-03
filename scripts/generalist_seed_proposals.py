"""Acquire and verify alternatives from independently fitted generalist parents."""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

from mlx_lm.tokenizer_utils import load

from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_distill import corpus
from scripts.generalist_material import DATA, OUT, ROOT, fingerprint, lines
from scripts.generalist_mine import FAMILIES, judgment, training_item
from scripts.generalist_panel import grams

ARMS = ("seed-12031-3072-q8", "seed-28019-3072-q8")
SPLIT = "seed-proposals"
PROTOCOL = "thinking-queued"


def historical_prompts(tok, inputs, protected, used_ids, used_hashes):
    # Public panel inputs only. Never use an archive's target or prediction.
    revision = "2c7b589d"
    listing = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", revision, "research/data"], text=True
    )
    paths = [
        p
        for p in listing.splitlines()
        if p.endswith(("-panel.json", "-validation.json", "-test.json", "-01.json"))
        and not any(
            s in p for s in ("locked", "sealed", "vault", "confirmation", "blind")
        )
    ]
    paths.append("research/diagnostics/procedure/transfer-panel.json")

    def inspect(node, key=""):
        if (
            key in {"prompt_ids", "dev_prompts"}
            and isinstance(node, list)
            and node
            and isinstance(node[0], int)
        ):
            protected.update(grams(node, 8))
        elif isinstance(node, dict):
            for k, v in node.items():
                if k not in {
                    "gold",
                    "answer",
                    "answers",
                    "target",
                    "solution",
                    "output",
                    "prediction",
                    "train_tokens",
                }:
                    inspect(v, k)
        elif isinstance(node, list):
            if node and not isinstance(node[0], int):
                for entry in node:
                    inspect(entry, key)
        elif isinstance(node, str):
            if key in {"id", "source_id", "dev_ids", "document_id", "source_key"}:
                used_ids.add(node)
            if key in {"question", "prompt", "dev_prompts", "user", "user_prompt"}:
                used_hashes.add(fingerprint(node))
                protected.update(grams(tok.encode(node), 8))

    for p in paths:
        data = subprocess.check_output(["git", "show", revision + ":" + p])

        inputs[revision + ":" + p] = hashlib.sha256(data).hexdigest()
        inspect(json.loads(data))
    return len(paths)


def enroll():
    data = corpus()
    inputs = {}
    excluded = data[:4096]
    for filename, pin in (
        ("training.jsonl", "training"),
        ("trajectory.jsonl", "trajectory-data"),
    ):
        path = DATA / filename
        if digest(path) != read(ROOT / (pin + ".json"))["sha256"]:
            raise ValueError(path)
        inputs[str(path)] = digest(path)
        excluded.extend(lines(path))
    previous = DATA / "training-errors.json"
    inputs[str(previous)] = digest(previous)
    if inputs[str(previous)] != read(ROOT / "training-errors.json")["sha256"]:
        raise ValueError(previous)
    existing = read(previous)
    used_ids = {str(r["source_id"]) for r in excluded} | {r["group"] for r in existing}
    used_hashes = {r["prompt_hash"] for r in excluded} | {
        r["id"].split("/", 1)[1] for r in existing
    }
    protected = set()
    for split in ("development", "confirmation", "transfer", "field"):
        path = DATA / (split + ".json")
        pin = (
            read(ROOT / "field.json")
            if split == "field"
            else read(ROOT / "panels.json")["splits"][split]
        )
        inputs[str(path)] = digest(path)
        if inputs[str(path)] != pin["sha256"]:
            raise ValueError(path)
        for r in read(path):
            protected.update(grams(r["prompt_ids"], 8))
    tok = load(local_snapshot())
    historical = historical_prompts(tok, inputs, protected, used_ids, used_hashes)
    ordered = sorted(
        data[4096:],
        key=lambda r: fingerprint("seed-proposals-30031/" + r["prompt_hash"]),
    )
    counts = Counter()
    rows = []
    for r in ordered:
        family = r["family"]
        if (
            family not in FAMILIES
            or counts[family] >= 256
            or str(r["source_id"]) in used_ids
            or r["prompt_hash"] in used_hashes
        ):
            continue
        item = training_item(r, tok, SPLIT)
        if item is None or grams(item["prompt_ids"], 1) & protected:
            continue
        del item["correct_ids"]
        counts[family] += 1
        used_ids.add(item["group"])
        used_hashes.add(r["prompt_hash"])
        rows.append(item)
    if {counts[f] for f in FAMILIES} != {256} or len(
        {r["group"] for r in rows}
    ) != 1024:
        raise ValueError(counts)
    target = DATA / (SPLIT + ".json")
    save(target, rows)
    save(
        ROOT / (SPLIT + ".json"),
        {
            "sha256": digest(target),
            "parent": read(ROOT / "distill-data.json")["sha256"],
            "design": digest(ROOT / (SPLIT + ".md")),
            "exclusions": inputs,
            "historical_panels": historical,
            "counts": counts,
        },
    )
    print(len(rows), counts, digest(target))


def collect():
    pin = read(ROOT / (SPLIT + ".json"))
    target = DATA / (SPLIT + ".json")
    if digest(target) != pin["sha256"]:
        raise ValueError("Changed training cohort")
    items = read(target)
    predictions = {}
    costs = {}
    from scripts.generalist_evaluate import serving_arm

    for arm in ARMS:
        release, bits = serving_arm(arm)
        weights = digest(release)
        folder = OUT / "generation" / SPLIT / PROTOCOL / "batch-8" / arm
        paths = sorted(folder.glob("*.json"))
        batches = [read(p) for p in paths]
        raw = [r for b in batches for r in b["rows"]]
        if [r["id"] for r in raw] != [r["id"] for r in items] or any(
            b["identity"]["cohort"] != pin["sha256"]
            or b["identity"]["model"] != weights
            or bits != 8
            or b["identity"]["quantization"] != "int8/g64"
            or b["identity"]["protocol"] != PROTOCOL
            or b["identity"]["stops"] != [248044, 248046]
            for b in batches
        ):
            raise ValueError(
                f"Incomplete acquisition for {arm}: {len(raw)}/{len(items)}"
            )
        predictions[arm] = raw
        costs[arm] = {
            "seconds": sum(b["batch_seconds"] for b in batches),
            "tokens": sum(len(r["ids"]) for r in raw),
            "capped": sum(r["capped"] for r in raw),
            "batches": {p.name: digest(p) for p in paths},
        }
    labels = []
    pairs = []
    counts = Counter()
    chosen = Counter()
    families = Counter()
    for item, a, b in zip(items, *predictions.values(), strict=True):
        outcomes = [
            judgment(item["family"], r["visible"], item["gold"])
            if r["closed_thought"] and not r["capped"] and r["visible"]
            else None
            for r in (a, b)
        ]
        flags = tuple(
            "unknown" if v is None else "correct" if v else "wrong" for v in outcomes
        )
        counts["/".join(flags)] += 1
        labels.append({"id": item["id"], "family": item["family"], "outcomes": flags})
        if set(flags) != {"correct", "wrong"}:
            continue
        yes = flags.index("correct")
        right, wrong = (a, b) if yes == 0 else (b, a)
        chosen[ARMS[yes]] += 1
        families[item["family"]] += 1
        pairs.append(
            {
                "id": item["id"],
                "group": item["group"],
                "family": item["family"],
                "p": item["prompt_ids"],
                "chosen_from": ARMS[yes],
                "rejected_from": ARMS[1 - yes],
                "chosen": right["ids"] + [248046],
                "rejected": wrong["ids"] + [248046],
                "chosen_visible": right["visible"],
                "rejected_visible": wrong["visible"],
            }
        )
    dest = DATA / "verified-seed-pairs.json"
    save(dest, pairs)
    qualified = (
        len(pairs) >= 64
        and len(families) >= 3
        and families["checked-report"] + families["checked-math"] >= 12
        and all(chosen[a] >= 12 for a in ARMS)
    )
    save(
        OUT / (SPLIT + ".json"),
        {
            "cohort": pin,
            "costs": costs,
            "counts": counts,
            "chosen_from": chosen,
            "families": families,
            "pairs": len(pairs),
            "data_sha256": digest(dest),
            "training_eligible": qualified,
            "outcomes": labels,
        },
    )
    print(len(pairs), families, chosen, qualified)


def run():
    from scripts.generalist_campaign import commands

    launch, _ = commands(
        Path("outputs/generalist-seed-proposals"), OUT / "campaign/seed-proposals.json"
    )
    for arm in ARMS:
        launch("evaluate", arm, SPLIT, "--protocol", PROTOCOL)
    collect()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("enroll", "collect", "run"))
    {"enroll": enroll, "collect": collect, "run": run}[cli.parse_args().stage]()
