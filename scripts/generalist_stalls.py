"""Replay the same stalled reasoning prefix, then intervene only at the thought boundary."""

import argparse
import json
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import mlx.core as mx
from mlx_lm.generate import batch_generate

from loopqwen.io import digest, read, save
from scripts.generalist_evaluate import load_arm
from scripts.generalist_fit import BUDGET
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_score import grade
from scripts.middle_depth_budget import worker

CLOSE = 248069


def trigger(ids, cap):
    """Return a real prefix length; reserve at least eight tokens for an answer."""
    counts = Counter()
    grams = []
    for i in range(8, min(len(ids), cap - 8) + 1):
        if i == 8 and CLOSE in ids[:8] or ids[i - 1] == CLOSE:
            break
        gram = tuple(ids[i - 8 : i])
        grams.append(gram)
        counts[gram] += 1
        if len(grams) > 57:
            counts[grams[-58]] -= 1
        if i >= 64 and counts[gram] >= 3:
            return i
    return None


def material(arm):
    cohort = DATA / "development.json"
    if digest(cohort) != read(ROOT / "panels.json")["splits"]["development"]["sha256"]:
        raise ValueError("Development sources differ")
    gold = read(cohort)
    files = sorted(
        (OUT / "generation/development/thinking/batch-8" / arm).glob("*.json")
    )
    generated = []
    for p in files:
        b = read(p)
        if b["identity"]["cohort"] != digest(cohort):
            raise ValueError(p)
        generated.extend(b["rows"])
    if [r["id"] for r in generated] != [r["id"] for r in gold]:
        raise ValueError("Incomplete original predictions")
    original = read(OUT / "scores/development/thinking/batch-8" / (arm + ".json"))[
        "rows"
    ]
    if [r["id"] for r in original] != [r["id"] for r in gold]:
        raise ValueError("Scores and original responses differ")
    chosen = []
    for g, r, s in zip(gold, generated, original, strict=True):
        boundary = trigger(r["ids"], g["cap"])
        if boundary is not None:
            chosen.append((g, r, s, boundary))
    return chosen, original, {p.name: digest(p) for p in files}


def enroll(arm):
    chosen, original, hashes = material(arm)
    receipt = {
        "originals": hashes,
        "requests": len(original),
        "capped": sum(r["capped"] for r in original),
        "flagged": len(chosen),
        "flagged_capped": sum(r["capped"] for _, r, _, _ in chosen),
        "flagged_correct": sum(s["primary"] for _, _, s, _ in chosen),
        "items": [{"id": g["id"], "prefix_length": i} for g, _, _, i in chosen],
    }
    save(OUT / "stall-enrollment" / (arm + ".json"), receipt)
    print(arm, {k: v for k, v in receipt.items() if k not in ("items", "originals")})


def audit(arm):
    chosen, original, hashes = material(arm)
    folder = OUT / "stall-intervention" / arm
    with worker("eval", "interrupt-thought-" + arm, root=OUT, budgets=BUDGET) as guard:
        model, tok, identity, _, _ = load_arm(arm)
        close = tok.encode("</think>\n\n", add_special_tokens=False)
        stops = sorted({tok.eos_token_id, tok.encode("<|im_end|>")[0]})
        tok.eos_token_ids = stops
        if close[0] != CLOSE:
            raise ValueError("Wrong closing-token ID")
        all_rows = []
        for start in range(0, len(chosen), 8):
            group = chosen[start : start + 8]
            path = folder / f"{start:04}.json"
            pin = {
                "model": identity,
                "raw": hashes,
                "trigger": digest(Path(__file__)),
                "close": close,
                "ids": [g["id"] for g, _, _, _ in group],
                "stops": stops,
            }
            if path.exists():
                existing = read(path)
                if existing["identity"] != pin:
                    raise ValueError(path)
                all_rows.extend(existing["rows"])
                continue
            rows = [
                {
                    "id": g["id"],
                    "family": g["family"],
                    "boundary": i,
                    "original_correct": s["primary"],
                }
                for g, _, s, i in group
            ]
            times = {}
            for label, insert in (("continue", []), ("deliver", close)):
                prompts = [
                    g["prompt_ids"] + r["ids"][:i] + insert for g, r, _, i in group
                ]
                caps = [g["cap"] - i - len(insert) for g, _, _, i in group]
                mx.synchronize()
                begin = time.monotonic()
                gen = batch_generate(
                    model,
                    tok,
                    prompts,
                    max_tokens=caps,
                    return_token_ids=True,
                    prefill_batch_size=min(4, len(group)),
                    completion_batch_size=len(group),
                    prefill_step_size=192,
                )
                mx.synchronize()
                times[label] = time.monotonic() - begin
                for out, (_, r, _, i), ids, cap in zip(
                    rows, group, gen.token_ids, caps, strict=True
                ):
                    raw = r["ids"][:i] + insert + ids
                    txt = tok.decode(raw)
                    out[label] = {
                        "suffix_ids": ids,
                        "visible": txt.partition("</think>")[2].strip(),
                        "capped": len(ids) >= cap,
                        "matches_original_tokens": raw == r["ids"],
                    }
                guard()
            save(path, {"identity": pin, "seconds": times, "rows": rows})
            all_rows.extend(rows)
    by_id = {g["id"]: g for g, _, _, _ in chosen}
    pending = []
    for row in all_rows:
        g = by_id[row["id"]]
        for kind in ("continue", "deliver"):
            b = row[kind]
            if g["grader"] == "ifeval":
                pending.append((b, {"gold": g["gold"], "answer": b["visible"]}))
            else:
                b["correct"] = grade(g, b["visible"]) and not b["capped"]
    if pending:
        p = subprocess.run(
            ["data/standard-five/env/bin/python", "scripts/generalist_ifeval.py"],
            input=json.dumps([q for _, q in pending]),
            capture_output=True,
            text=True,
            check=True,
        )
        for (b, _), flag in zip(
            pending, json.loads(p.stdout.strip().splitlines()[-1]), strict=True
        ):
            b["correct"] = flag and not b["capped"]
    counts = defaultdict(Counter)
    for row in all_rows:
        c, d = row["continue"], row["deliver"]
        for family in ("all", row["family"]):
            counts[family].update(
                {
                    "flagged": 1,
                    "natural_correct": c["correct"],
                    "intervened_correct": d["correct"],
                    "rescues": d["correct"] and not c["correct"],
                    "spoils": c["correct"] and not d["correct"],
                    "natural_token_parity": c["matches_original_tokens"],
                    "natural_capped": c["capped"],
                    "intervened_capped": d["capped"],
                    "natural_tokens": len(c["suffix_ids"]),
                    "intervened_tokens": len(d["suffix_ids"]) + len(close),
                }
            )
    unchanged = sum(r["primary"] for r in original if r["id"] not in by_id)
    save(
        folder / "summary.json",
        {
            "original_requests": len(original),
            "unflagged_correct": unchanged,
            "comparison": counts,
            "pair_outcomes": [
                {
                    "id": r["id"],
                    "continue": r["continue"]["correct"],
                    "deliver": r["deliver"]["correct"],
                }
                for r in all_rows
            ],
            "scope": "Post hoc diagnostic at the first pre-delivery repeated phrase. Both branches recompute the identical recorded prefix and share the original total budget. All real suffixes and both replay costs are retained. Natural replay can diverge from the archived batch. Unflagged outputs are reused. Live end-to-end latency requires an online benchmark.",
        },
    )
    print(arm, dict(counts["all"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("enroll", "run"))
    p.add_argument("arms", nargs="+")
    args = p.parse_args()
    for name in args.arms:
        (enroll if args.action == "enroll" else audit)(name)
