"""Enroll strict IFEval prompts and independent DROP development passages."""

import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from loopqwen.evaluation.mechanism import packed
from loopqwen.identity import fingerprint
from loopqwen.io import digest, read, save
from loopqwen.qwen_tools import render
from loopqwen.research.cross_view_study import tokenizer
from scripts.loopqwen_v2_common import MODELS
from scripts.loopqwen_v2_seal import VAULT, ROOT

IFEVAL_REV = "966cd89545d6b6acfd7638bc708b98261ca58e84"


def freeze():
    VAULT.mkdir(parents=True, exist_ok=True)
    path = VAULT / "ifeval-input.jsonl"
    url = f"https://huggingface.co/datasets/google/IFEval/resolve/{IFEVAL_REV}/ifeval_input_data.jsonl"
    if not path.exists():
        with urlopen(url, timeout=30) as source:
            pending = path.with_suffix(".tmp")
            pending.write_bytes(source.read())
            pending.rename(path)
    data = [json.loads(line) for line in path.read_text().splitlines()]
    rows = []
    for item in sorted(data, key=lambda r: fingerprint([89143, r["key"]]))[:64]:
        rows.append(
            dict(task="ifeval", id=str(item["key"]), question=item["prompt"], gold=item)
        )
    drop = Path("data/research_external/drop_dataset.zip")
    with ZipFile(drop) as zipfile:
        passages = json.loads(zipfile.read("drop_dataset/drop_dataset_dev.json"))
    for key in sorted(passages, key=lambda k: fingerprint([89143, k]))[:64]:
        passage = passages[key]
        r = min(passage["qa_pairs"], key=lambda v: fingerprint([89143, v["query_id"]]))
        rows.append(
            dict(
                task="drop",
                id=r["query_id"],
                group=key,
                question=passage["passage"] + " " + r["question"],
                gold=[r["answer"], *r.get("validated_answers", [])],
            )
        )
    tok = tokenizer({"checkpoint": str(MODELS / "base")})
    for row in rows:
        text = render(tok, [dict(role="user", content=row["question"])], [])
        row["prompt_hash"] = fingerprint(tok.encode(text, add_special_tokens=False))
    payload = VAULT / "secondary.json.gz"
    packed(payload, rows)
    site = Path("data/standard-five/env/lib/python3.12/site-packages/lm_eval/tasks")
    info = dict(
        rows=len(rows),
        counts={"ifeval": 64, "drop": 64},
        dataset_sha256={url: digest(path), str(drop): digest(drop)},
        prompts=fingerprint([r["prompt_hash"] for r in rows]),
        gold=fingerprint([r["gold"] for r in rows]),
        payload=digest(payload),
        scorers={
            s: digest(site / s)
            for s in (
                "ifeval/utils.py",
                "ifeval/instructions_registry.py",
                "ifeval/instructions.py",
                "ifeval/instructions_util.py",
                "drop/utils.py",
            )
        },
        gates="Secondary only. Strict per-prompt IFEval; DROP EM and F1 with accepted references.",
    )
    lock = ROOT / "secondary-hashes.json"
    if lock.exists() and read(lock) != info:
        raise ValueError("Secondary enrollment differs")
    save(lock, info)


if __name__ == "__main__":
    freeze()
