"""Verify both filing presentations, independent reference operands and test-source separation."""

import json
from collections import Counter
from hashlib import sha256

import numpy as np
from mlx_lm.tokenizer_utils import load

from loopqwen.generalist_cli import prompt_ids
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_calculator_results import verify_published_exhibit
from scripts.generalist_filing_fit import FOLDER, PIN, TRAIN
from scripts.generalist_material import DATA, EXT, OUT, lines


def fp(tokens):
    return sha256(json.dumps(tokens, separators=(",", ":")).encode()).digest()


def audit():
    pin = read(PIN)
    rows = list(lines(TRAIN))
    if digest(TRAIN) != pin["training"]:
        raise ValueError("Training input changed")
    train_source = EXT / "finqa/train.json"
    all_pages = OUT / "calculator-learning/training-exhibits.json"
    if (
        digest(train_source) != pin["source_parts"]["train"]
        or digest(all_pages) != pin["worlds"]
    ):
        raise ValueError("Different publisher sources")
    ids = {r["source"] for r in rows if "filing" in r}
    original = {p["id"]: p for p in read(train_source) if p["id"] in ids}
    worlds = {w["id"]: w for w in read(all_pages)["worlds"] if w["id"] in ids}
    if original.keys() != ids or worlds.keys() != ids:
        raise ValueError("A filing is absent from the publisher training split")
    # Read operative evidence and execute both editions independently of the model's step targets.
    operands = sum(
        verify_published_exhibit(w, original[key]) for key, w in worlds.items()
    )
    tok = load(local_snapshot())
    keys = set()
    contrasts = 0
    for r in rows:
        if "filing" not in r:
            continue
        k = r["source"], r["edition"], r["query"]
        if k in keys:
            raise ValueError("Duplicate fork")
        keys.add(k)
        w = worlds[k[0]]
        f = w["forks"][2 * k[1] + k[2]]
        plain = original[k[0]]
        narrative = "\n".join(plain["pre_text"] + plain["post_text"]).strip()
        full = (
            "Context from the original filing. The displayed exhibit governs this question.\n"
            + narrative
            + "\n\n"
            + f["prompt"]
        )
        if (
            prompt_ids(tok, full, False) != r["filing"]
            or prompt_ids(tok, f["prompt"], False) != r["compact"]
        ):
            raise ValueError("Writer saw a different public document")
        contrasts += r["compact"] != r["filing"]
    signatures = {fp(r[key]) for r in rows for key in ("filing", "compact") if key in r}
    overlap = {}
    for split in (
        "development",
        "calculator-exhibits",
        "calculator-tatqa",
        "report-context",
    ):
        public = DATA / (split + ".json")
        panel = {fp(r["prompt_ids"]) for r in read(public)}
        overlap[split] = {
            "sha256": digest(public),
            "matching_prompts": len(signatures & panel),
        }
    if contrasts != 384 or any(v["matching_prompts"] for v in overlap.values()):
        raise ValueError(
            "Missing presentation contrast or exact evaluation prompt collision"
        )
    save(
        FOLDER / "source-audit.json",
        {
            "enrollment": digest(PIN),
            "publisher_training_pages": len(ids),
            "company_count": len({w["company"] for w in worlds.values()}),
            "verified_forks": len(keys),
            "independently_rebound_operands": operands,
            "changed_evidence_presentations": contrasts,
            "question_origins": Counter(
                w.get("question_origin", "publisher wording") for w in worlds.values()
            ),
            "measured_prompt_overlap": overlap,
            "shifted_length_quantiles": {
                m: np.quantile(
                    pin["lengths"][m], [0, 0.25, 0.5, 0.75, 0.95, 1]
                ).tolist()
                for m in ("compact", "filing")
            },
        },
    )
    print(len(keys), operands, overlap)


if __name__ == "__main__":
    audit()
