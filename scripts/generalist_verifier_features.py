"""Extract order-antisymmetric verifier features from the enrolled frozen reader."""

import argparse
import re
import time
from pathlib import Path

import mlx.core as mx

from loopqwen.answer_revision import comparison_prompt, logit_margin
from loopqwen.episodic import project
from loopqwen.io import digest, read, save
from loopqwen.verifier_readout import cached_rows
from scripts.generalist_evaluate import load_arm
from scripts.generalist_service_retry import ARMS, CHOICES, PUBLIC
from scripts.generalist_verifier_pairs import DEST, PIN, TRAIN
from scripts.middle_depth_budget import worker

READERS = tuple(a for a in ARMS if a != "base")
CACHE = Path("checkpoints/generalist/verifier-features")
BUDGET = {"fit": 2160, "eval": 300}


def allocation(arm, stage):
    return {
        "root": DEST,
        "budgets": BUDGET,
        "group_budget": ("readout-" + stage + "-" + arm, BUDGET[stage] / len(READERS)),
    }


def authorized():
    gate = read(DEST / "opportunity.json")
    pin = read(PIN)
    if (
        not gate["eligible"]
        or gate["corpus"] != digest(PIN)
        or pin["pairs"] != digest(TRAIN)
    ):
        raise ValueError("Replicated rescue opportunity or training corpus differs")
    from scripts.generalist_service_retry import DEST as retry

    for arm in READERS:
        if gate["arms"][arm]["source"] != digest(retry / (arm + ".json")):
            raise ValueError("Different sampled responses")


def examples(arm, split):
    if split == "corpus":
        return read(TRAIN)
    public = {r["id"]: r["prompt"] for r in read(PUBLIC)}
    return [
        {
            "id": r["id"],
            "question": public[r["id"]],
            "A": r["first"],
            "B": r["second"],
            "original_margin": r["log_odds_for_retry"],
        }
        for p in sorted((CHOICES / arm).glob("*.json"))
        for r in read(p)["rows"]
        if r["reason"] == "checked"
    ]


def shortcuts(row, tokenizer):
    a, b = (row[k]["answer"] for k in ("A", "B"))
    na, nb = (len(tokenizer.encode(t, add_special_tokens=False)) for t in (a, b))
    words = set(re.findall(r"\w+", row["question"].casefold()))

    def overlap(answer):
        tokens = set(re.findall(r"\w+", answer.casefold()))
        return len(words & tokens) / max(1, len(tokens))

    return [(nb - na) / max(1, na + nb), overlap(b) - overlap(a)]


def hidden_rows(model, inputs, labels):
    width = max(map(len, inputs))
    padded = mx.array([ids + [0] * (width - len(ids)) for ids in inputs])
    last = mx.array([len(ids) - 1 for ids in inputs])
    states = model.hidden(padded)[mx.arange(len(inputs)), last]
    logits = project(model.text, states)[:, mx.array(labels)].astype(mx.float32)
    return states.astype(mx.float32), logits[:, 1] - logits[:, 0]


def extract(arm, split):
    authorized()
    rows = examples(arm, split)
    stage = "fit" if split == "corpus" else "eval"
    with worker(
        stage, "features-" + split + "-" + arm, **allocation(arm, stage)
    ) as guard:
        model, tok, sha, _, _ = load_arm(arm)
        labels = [tok.encode(k, add_special_tokens=False) for k in "AB"]
        if any(len(v) != 1 for v in labels):
            raise ValueError(labels)
        labels = [v[0] for v in labels]
        ordered = []
        for r in rows:
            a, b = r["A"], r["B"]
            ids = [
                comparison_prompt(tok, r["question"], *order)
                for order in ((a, b), (b, a))
            ]
            ordered.append((max(map(len, ids)), r["id"], ids, r))
        ordered.sort(key=lambda v: (v[0], v[1]))
        checks = []
        for q in range(4):
            guard()
            start = min(len(ordered) - 4, len(ordered) * q // 4)
            group = ordered[max(start, 0) : max(start, 0) + 4]
            if not group:
                continue
            seqs = [seq for v in group for seq in v[2]]
            _, logits = hidden_rows(model, seqs, labels)
            _, reference = cached_rows(model, seqs, labels)
            for i, (_, key, ids, _) in enumerate(group):
                direct = [logit_margin(model, seq, labels) for seq in ids]
                original = (direct[0] - direct[1]) / 2
                cached = float((reference[2 * i] - reference[2 * i + 1]) / 2)
                if original != cached:
                    raise ValueError(
                        (
                            "Fresh serial feature extraction changed the deployed margin",
                            key,
                            original,
                            cached,
                        )
                    )
                checks.append(
                    {
                        "id": key,
                        "cached": cached,
                        "batched": float((logits[2 * i] - logits[2 * i + 1]) / 2),
                    }
                )
        disagreements = sum((v["cached"] > 0) != (v["batched"] > 0) for v in checks)
        use_serial = split == "service" or disagreements > 0
        extract_rows = cached_rows if use_serial else hidden_rows
        root = CACHE / arm / split
        root.mkdir(parents=True, exist_ok=True)
        batches = []
        for start in range(0, len(ordered), 32):
            group = ordered[start : start + 32]
            file = root / f"{start:04d}.safetensors"
            receipt = file.with_suffix(".json")
            identity = {
                "model": sha,
                "pairs": digest(PIN),
                "opportunity": digest(DEST / "opportunity.json"),
                "extractor": digest(Path(__file__)),
                "serial_path": digest(Path("loopqwen/verifier_readout.py")),
                "serial": use_serial,
                "ids": [v[1] for v in group],
            }
            if receipt.exists():
                old = read(receipt)
                if old["identity"] != identity or digest(file) != old["sha256"]:
                    raise ValueError(file)
                batches.append(old)
                continue
            begin = time.monotonic()
            vectors, margins, cheap = [], [], []
            for j in range(0, len(group), 4):
                guard()
                block = group[j : j + 4]
                h, logits = extract_rows(
                    model, [seq for v in block for seq in v[2]], labels
                )
                features = ((h[::2] - h[1::2]) / 2).astype(mx.float16)
                baseline = (logits[::2] - logits[1::2]) / 2
                mx.eval(features, baseline)
                vectors.append(features)
                margins.append(baseline)
                cheap.extend(shortcuts(v[3], tok) for v in block)
                if split == "service":
                    for value, entry in zip(baseline.tolist(), block, strict=True):
                        if value != entry[3]["original_margin"]:
                            raise ValueError(
                                (
                                    "Service margin differs from frozen retry",
                                    entry[1],
                                    value,
                                    entry[3]["original_margin"],
                                )
                            )
            tmp = root / (file.stem + ".tmp.safetensors")
            mx.save_safetensors(
                str(tmp),
                {
                    "features": mx.concatenate(vectors),
                    "margin": mx.concatenate(margins),
                    "cheap": mx.array(cheap, dtype=mx.float32),
                },
            )
            tmp.replace(file)
            rec = {
                "identity": identity,
                "sha256": digest(file),
                "seconds": time.monotonic() - begin,
                "serialized_bytes": file.stat().st_size,
                "peak_mlx_bytes": mx.get_peak_memory(),
            }
            save(receipt, rec)
            batches.append(rec)
        errors = [abs(v["cached"] - v["batched"]) for v in checks]
        result = {
            "model": sha,
            "split": split,
            "rows": len(rows),
            "blocks": [r["sha256"] for r in batches],
            "bytes": sum(r["serialized_bytes"] for r in batches),
            "seconds": sum(r["seconds"] for r in batches),
            "checks": checks,
            "serial": use_serial,
            "maximum_checked_margin_delta": max(errors, default=0),
            "decision_disagreements": sum(
                (v["cached"] > 0) != (v["batched"] > 0) for v in checks
            ),
        }
        save(DEST / "features" / arm / (split + ".json"), result)
        print(arm, split, len(rows), result["decision_disagreements"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=READERS)
    cli.add_argument("split", choices=("corpus", "service"))
    a = cli.parse_args()
    extract(a.arm, a.split)
