"""Pair real, completed student errors with verified training answers from unused sources."""

import argparse
import math
import re
from collections import Counter

from mlx_lm.tokenizer_utils import load
from loopqwen.calculator_tool import execute
from loopqwen.generate_cli import render
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_distill import corpus
from scripts.generalist_material import DATA, OUT, ROOT, fingerprint
from scripts.report_calculation_material import scalar

FAMILIES = ("checked-report", "checked-math", "grounded-inference", "explained-science")


def enroll():
    tok = load(local_snapshot())
    pool = sorted(
        corpus()[4096:], key=lambda x: fingerprint("mine/2734/" + x["prompt_hash"])
    )
    rows = []
    seen = set()
    counts = Counter()
    for r in pool:
        f = r["family"]
        if f not in FAMILIES or counts[f] >= 128 or (f, r["source_id"]) in seen:
            continue
        prompt = tok.decode(r["p"])
        answer = tok.decode(r["a"])
        if prompt.endswith("<think>\n"):
            question = prompt.split("<|im_start|>user\n", 1)[1].rsplit("<|im_end|>", 1)[
                0
            ]
            reason, sep, final = answer.partition("</think>")
            if not sep:
                raise ValueError("Missing target boundary")
            final = final.removesuffix("<|im_end|>").strip()
        else:
            if not prompt.endswith("\nAnswer:"):
                raise ValueError("Unknown plain prompt")
            question = prompt.removesuffix("\nAnswer:")
            parts = answer.removesuffix("<|endoftext|>").strip().splitlines()
            final = parts[-1].strip()
            reason = "\n".join(parts[:-1])
        ids = tok.encode(render(tok, question, True)[0])
        target = tok.encode(reason.strip() + "\n</think>\n\n" + final + "<|im_end|>")
        if len(ids) + len(target) > 1024:
            continue
        counts[f] += 1
        seen.add((f, r["source_id"]))
        rows.append(
            {
                "id": "mine/" + r["prompt_hash"],
                "group": str(r["source_id"]),
                "family": f,
                "prompt": question,
                "prompt_ids": ids,
                "gold": final,
                "correct_ids": target,
                "cap": 384,
            }
        )
    if any(counts[f] != 128 for f in FAMILIES):
        raise ValueError(counts)
    path = DATA / "training-errors.json"
    save(path, rows)
    save(
        ROOT / "training-errors.json",
        {
            "sha256": digest(path),
            "counts": counts,
            "parent_corpus": read(ROOT / "distill-data.json")["sha256"],
            "selection": "512 distinct source IDs selected by hash from beyond row 4096 of the training-only corpus. All answering prompts use the deployed thinking template. Gold and reference targets stay outside generation.",
        },
    )
    print(counts)


def judgment(family, answer, gold):
    text = answer.replace("**", "").strip().rstrip(".").strip()
    if family == "grounded-inference":
        return (
            text.lower() == gold.lower()
            if text.lower() in {"true", "false", "uncertain"}
            else None
        )
    if family == "explained-science":
        m = re.fullmatch(r"(?:[Aa]nswer\s*:\s*)?\(?([A-H])\)?", text)
        return m[1] == gold if m else None
    number = r"[+-]?(?:\d[\d,]*(?:\.\d*)?|\.\d+)"
    # A single unambiguous value only. Compound explanations cannot supply a
    # verified negative, since trailing numerals can be unrelated to the answer.
    pattern = rf"\$?\s*({number})\s*(%|percent|thousand|million|billion)?"
    g = re.fullmatch(pattern, gold, re.I)
    if not g:
        return None
    tol = 0.005 if family == "checked-report" else 0.000001
    if "=" in text:
        parts = text.split("=")
        if len(parts) != 2:
            return None
        expression, text = parts
        try:
            actual = float(
                execute([expression.replace(",", "").replace("−", "-").strip()])[0]
            )
        except (ValueError, ArithmeticError, SyntaxError):
            return None
        # A false equality with a correct reference expression isolates a wrong
        # delivery. Arbitrary calculations mixed into prose remain unverified.
        if not math.isclose(actual, float(scalar(g[1])), rel_tol=1e-6, abs_tol=tol):
            return None
    p = re.fullmatch(pattern, text.strip(), re.I)
    if not p:
        return None
    x, y = float(scalar(p[1])), float(scalar(g[1]))
    u, v = (m[2].lower() if m[2] else "" for m in (p, g))
    if u == "percent":
        u = "%"
    if v == "percent":
        v = "%"
    if u != v:
        return None
    return math.isclose(x, y, rel_tol=1e-6, abs_tol=tol)


def mine(arm):
    path = DATA / "training-errors.json"
    if digest(path) != read(ROOT / "training-errors.json")["sha256"]:
        raise ValueError(path)
    rows = read(path)
    folder = OUT / "generation/training-errors/thinking/batch-8" / arm
    generated = [r for p in sorted(folder.glob("*.json")) for r in read(p)["rows"]]
    if [r["id"] for r in generated] != [r["id"] for r in rows]:
        raise ValueError("incomplete or misordered mining panel")
    tok = load(local_snapshot())
    eos = tok.encode("<|im_end|>", add_special_tokens=False)
    counts = Counter()
    accepted = []
    for r, p in zip(rows, generated, strict=True):
        flag = (
            judgment(r["family"], p["visible"], r["gold"])
            if p["visible"] and not p["capped"]
            else None
        )
        tag = "unknown" if flag is None else "correct" if flag else "wrong"
        counts[(r["family"], tag)] += 1
        if flag is None:
            continue
        accepted.append(
            {
                "id": r["id"],
                "source": r["family"],
                "p": r["prompt_ids"],
                "chosen": p["ids"] + eos if flag else r["correct_ids"],
                "rejected": None if flag else p["ids"] + eos,
                "student_correct": flag,
            }
        )
    dest = DATA / ("mined-" + arm + ".json")
    save(dest, accepted)
    save(
        OUT / "mining" / (arm + ".json"),
        {
            "data": digest(dest),
            "source": digest(path),
            "counts": {"/".join(k): v for k, v in counts.items()},
            "identities": [[r["id"], r["student_correct"]] for r in accepted],
        },
    )
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    a = p.parse_args()
    enroll() if a.arm == "enroll" else mine(a.arm)
