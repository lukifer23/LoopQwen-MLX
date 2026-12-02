"""Freeze item- and token-addressed ordinary retention panels from the pinned local parquet."""

import json
import math
from pathlib import Path

import pyarrow.parquet as pq

from loopqwen.export_runtime import load_export_tokenizer
from loopqwen.io import digest, read, save
from loopqwen.v3.features import BASE
from scripts.native_handoff_panel import ROOT, identity


def main():
    old = Path("docs/measurements/middle-depth/standard-five")
    history = read(old / "enrollment.json")["tasks"]
    prior = read("research/diagnostics/loopqwen-v2/public-enrollment.json")["indices"]
    scores = read(old / "result.json")["benchmarks"]
    tok = load_export_tokenizer(
        BASE, eos_token_ids=[read(BASE / "config.json")["text_config"]["eos_token_id"]]
    )
    rows = []
    seen = set()
    ns = {"arc_challenge": 450, "sciq": 230, "winogrande": 600}
    fractions = []
    for task, n in ns.items():
        meta = history[task]
        path = Path("data/standard-five") / (task + ".parquet")
        assert digest(path) == meta["sha"]
        data = pq.read_table(path).to_pylist()
        forbidden = set(prior[task]) | set(meta["indices"])
        if task in ("arc_challenge", "sciq"):
            forbidden.update(range(300))
        available = sorted(
            set(range(len(data))) - forbidden, key=lambda i: identity([31043, task, i])
        )
        count = 0
        for i in available:
            r = data[i]
            text = r.get("question", r.get("sentence"))
            if text.casefold().strip() in seen:
                continue
            seen.add(text.casefold().strip())
            free = count >= n
            if free and task != "sciq":
                break
            if task == "winogrande":
                left, right = text.split("_")
                ctx = [left + r["option1"], left + r["option2"]]
                choices = [" " + right.strip()] * 2
                gold = int(r["answer"]) - 1
            else:
                prompt = f"Question: {text}\nAnswer:"
                if task == "sciq" and not free:
                    prompt = r["support"].lstrip() + "\n" + prompt
                choices = (
                    r["choices"]["text"]
                    if task == "arc_challenge"
                    else [
                        r["distractor1"],
                        r["distractor2"],
                        r["distractor3"],
                        r["correct_answer"],
                    ]
                )
                gold = (
                    r["choices"]["label"].index(r["answerKey"])
                    if task == "arc_challenge"
                    else 3
                )
                ctx = [prompt] * len(choices)
                choices = [" " + c for c in choices]
            if free:
                payload = {
                    "task": task,
                    "index": i,
                    "split": "free",
                    "prompt": tok.encode(ctx[0]),
                    "gold": choices[gold].strip(),
                    "budget": 24,
                }
            else:
                parts = []
                for context, choice in zip(ctx, choices):
                    p = tok.encode(context.rstrip())
                    whole = tok.encode(context + choice)
                    assert p and whole[: len(p)] == p and len(whole) > len(p)
                    parts.append([p, whole[len(p) :], len(choice[1:])])
                payload = {
                    "task": task,
                    "index": i,
                    "split": "likelihood",
                    "requests": parts,
                    "gold": gold,
                    "norm": task != "winogrande",
                }
            rows.append(dict(id=payload["split"] + "-" + identity(payload), **payload))
            count += 1
            if count == n + (128 if task == "sciq" else 0):
                break
        assert count == n + (128 if task == "sciq" else 0)
        fractions.append(n * (scores[task]["gains"] + scores[task]["losses"]) / 50)
    path = ROOT / "retention.jsonl"
    path.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
    discord = sum(fractions) / sum(ns.values())
    save(
        ROOT / "retention-design.json",
        {
            "panel": digest(path),
            "counts": ns,
            "free_sciq": 128,
            "seed": 31043,
            "sources": {k: history[k]["sha"] for k in ns},
            "historical_discordance": discord,
            "power_approximation": "Paired binary difference; true delta zero, two-sided 95% lower bound > -0.03, 80% power; historical standard-five task-weighted discordance.",
            "approximate_n": math.ceil(discord * (1.959964 + 0.841621) ** 2 / 0.03**2),
            "free_scorer": "Casefold and collapse whitespace, exact entire generated line, stop at newline or EOS, 24 tokens. Report separately.",
        },
    )


if __name__ == "__main__":
    main()
