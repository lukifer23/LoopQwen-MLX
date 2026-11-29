"""Freeze label-free expansions of the five original harness tasks and their token IDs."""

import hashlib
import json
from pathlib import Path
import sys
import subprocess

from loopqwen.io import digest, read, save
from scripts.middle_depth_bench_sources import task_rows

ROOT = Path("research/diagnostics/loopqwen-v2")
VAULT = Path("data/loopqwen-v2/public")
TOK = Path("exports/standalone-middle-576/base/tokenizer.json")


def freeze():
    selection = read(ROOT / "public-enrollment.json")
    requests = []
    answers = {}
    for task, indices in selection["indices"].items():
        upstream, ds, old, meta = task_rows(task)
        assert not set(old) & set(indices) and all(
            meta[k] == v for k, v in selection["upstream"][task].items()
        )
        for i in indices:
            doc = ds[i]
            instance = upstream.construct_requests(
                doc, upstream.fewshot_context(doc, 0), metadata=(task, i, 1)
            )
            args = [list(x.args) for x in instance]
            key = f"{task}/{i}"
            requests.append(
                dict(
                    key=key,
                    requests=args,
                    sha=hashlib.sha256(
                        json.dumps(args, ensure_ascii=False).encode()
                    ).hexdigest(),
                )
            )
            answers[key] = int(
                upstream.doc_to_text(doc)
                if upstream.multiple_input
                else upstream.doc_to_target(doc)
            )
    save(VAULT / "requests.json", requests)
    save(VAULT / "gold.json", answers)
    subprocess.run(
        [".venv/bin/python", "-m", "scripts.loopqwen_v2_public", "tokens"], check=True
    )


def freeze_tokens():
    from tokenizers import Tokenizer

    def sha(value):
        return hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    tokenizer = Tokenizer.from_file(str(TOK))
    requests = read(VAULT / "requests.json")
    tokens = {}
    for row in requests:
        ids = []
        for prompt, continuation in row["requests"]:
            prefix = tokenizer.encode(prompt.rstrip(), add_special_tokens=False).ids
            whole = tokenizer.encode(
                prompt + continuation, add_special_tokens=False
            ).ids
            if (
                not prefix
                or whole[: len(prefix)] != prefix
                or len(whole) <= len(prefix)
            ):
                raise ValueError("Ambiguous tokenizer boundary")
            ids.append([prefix, whole[len(prefix) :]])
        tokens[row["key"]] = sha(ids)
    save(VAULT / "tokens.json", tokens)
    info = dict(
        enrollment=digest(ROOT / "public-enrollment.json"),
        rows=len(requests),
        tokenizer=digest(TOK),
        files={
            f: digest(VAULT / f) for f in ("requests.json", "tokens.json", "gold.json")
        },
        harness="0.4.13",
    )
    manifest = ROOT / "public-hashes.json"
    if manifest.exists() and read(manifest) != info:
        raise ValueError("Expanded panel differs")
    save(manifest, info)


if __name__ == "__main__":
    freeze_tokens() if sys.argv[1:] == ["tokens"] else freeze()
