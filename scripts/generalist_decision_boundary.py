"""Intervene on a publisher's operands or calculator return in ordinary free generation."""

import argparse
import re
import time
from fractions import Fraction
from pathlib import Path

import mlx.core as mx
from mlx_lm.generate import batch_generate

from loopqwen.calculator_tool import execute
from loopqwen.generalist_calculator import decimal_answer, deliver
from loopqwen.generate_cli import render
from loopqwen.io import digest, read, save
from scripts.audit_gsm_equations import amount
from scripts.generalist_calculator_results import paired
from scripts.generalist_content import content
from scripts.generalist_decision_teacher import ARMS, EVAL, FOLDER
from scripts.generalist_evaluate import load_arm
from scripts.generalist_fit import BUDGET
from scripts.generalist_material import DATA, EXT, OUT, ROOT, lines
from scripts.generalist_score import grade
from scripts.middle_depth_budget import worker

DESIGN = ROOT / "decision-boundary.md"
PIN = DESIGN.with_suffix(".json")
CORPUS = DATA / "development.json"
SOURCE = EXT / "gsm-test-official.jsonl"
MODES = ("unaided", "expressions", "return", "wrong")
READERS = ("base", ARMS[1])
DEST = FOLDER / "boundary"


def enroll():
    gold = {r["question"]: r["answer"] for r in lines(SOURCE)}
    rows = []
    excluded = {}
    for r in read(CORPUS):
        if r["family"] != "grade-school-math":
            continue
        work, final = gold[r["prompt"]].rsplit("####", 1)
        eq = [s.replace(",", "") for s in re.findall(r"<<([^<>]+)>>", work)]
        try:
            values = execute(eq, check_equalities=True)
            lhs = [s.split("=")[0] for s in eq]
            if [amount(s) for s in lhs] != values:
                raise ValueError("independent operand check failed")
            actual = Fraction(final.strip().replace(",", ""))
            if values[-1] != actual:
                raise ValueError("last annotation differs from publisher final")
            if not grade(r, decimal_answer(actual)):
                raise ValueError("ordinary scorer disagrees")
        except (ValueError, ArithmeticError, SyntaxError) as exc:
            excluded[r["id"]] = str(exc)
            continue
        rows.append(
            {
                "id": r["id"],
                "expressions": lhs,
                "return": decimal_answer(actual),
                "wrong": decimal_answer(actual + 1),
            }
        )
    if len(rows) + len(excluded) != 32 or not rows:
        raise ValueError("Missing registered questions")
    save(
        PIN,
        {
            "design": digest(DESIGN),
            "code": digest(Path(__file__)),
            "cohort": digest(CORPUS),
            "source": digest(SOURCE),
            "rows": rows,
            "excluded": excluded,
        },
    )
    print(len(rows), len(excluded))


def run(arm):
    pin = read(PIN)
    for path, field in (
        (DESIGN, "design"),
        (Path(__file__), "code"),
        (CORPUS, "cohort"),
        (SOURCE, "source"),
    ):
        if digest(path) != pin[field]:
            raise ValueError(path)
    gold = {r["id"]: r for r in read(CORPUS)}
    result = {m: {} for m in MODES}
    with worker(
        "eval",
        "decision-boundary-" + arm,
        root=OUT,
        budgets=BUDGET,
        group_budget=EVAL,
        additional_budget=("decision-school-boundary", 180),
    ) as guard:
        model, tok, ident, _, _ = load_arm(arm)
        tok.eos_token_ids = [248044, 248046]
        ident = {"model": ident, "enrollment": digest(PIN), "cap": 384}
        for start in range(0, len(pin["rows"]), 8):
            subset = pin["rows"][start : start + 8]
            for mode in MODES:
                path = DEST / arm / f"{start:03d}-{mode}.json"
                if not path.exists():
                    guard()
                    prompts = []
                    for r in subset:
                        g = gold[r["id"]]
                        extra = ""
                        if mode == "expressions":
                            extra = (
                                "\n\nCalculator expressions in solution order:\n"
                                + "\n".join(r["expressions"])
                            )
                        elif mode in ("return", "wrong"):
                            extra = (
                                "\n\nCalculator return for the requested quantity: "
                                + r[mode]
                            )
                        prompt = tok.encode(render(tok, g["prompt"] + extra, True)[0])
                        if g["cap"] != 384 or (
                            mode == "unaided" and prompt != g["prompt_ids"]
                        ):
                            raise ValueError("Changed native prompt or allowance")
                        prompts.append(prompt)
                    mx.synchronize()
                    begin = time.monotonic()
                    ids = batch_generate(
                        model,
                        tok,
                        prompts,
                        max_tokens=[384] * len(prompts),
                        return_token_ids=True,
                        prefill_batch_size=4,
                        completion_batch_size=8,
                        prefill_step_size=192,
                    ).token_ids
                    mx.synchronize()
                    elapsed = time.monotonic() - begin
                    replies = []
                    for r, tokens, prompt in zip(subset, ids, prompts, strict=True):
                        tokens = list(map(int, tokens))
                        text = tok.decode(tokens)
                        visible = text.partition("</think>")[2].strip()
                        capped = len(tokens) >= 384
                        action = deliver(visible, finished=not capped)
                        g = gold[r["id"]]
                        replies.append(
                            {
                                "id": r["id"],
                                "prompt_ids": prompt,
                                "tokens": tokens,
                                "text": text,
                                "capped": capped,
                                "action": action,
                                "correct": not capped and grade(g, action["answer"]),
                                "content": content(g, visible),
                                "delivered_wrong_value": not capped
                                and grade(
                                    {**g, "gold": [r["wrong"]]}, action["answer"]
                                ),
                            }
                        )
                    save(
                        path,
                        {
                            "identity": ident,
                            "mode": mode,
                            "seconds": elapsed,
                            "rows": replies,
                        },
                    )
                data = read(path)
                if data["identity"] != ident or [r["id"] for r in data["rows"]] != [
                    r["id"] for r in subset
                ]:
                    raise ValueError(path)
                result[mode].update({r["id"]: r for r in data["rows"]})
    flags = lambda mode: {k: r["correct"] for k, r in result[mode].items()}
    summary = {
        m: {
            "n": len(rows),
            "exact": sum(r["correct"] for r in rows.values()),
            "content": sum(r["content"] for r in rows.values()),
            "capped": sum(r["capped"] for r in rows.values()),
            "wrong_value": sum(r["delivered_wrong_value"] for r in rows.values()),
            "vs_unaided": paired(flags(m), flags("unaided")),
        }
        for m, rows in result.items()
    }
    save(
        DEST / (arm + ".json"),
        {
            "identity": ident,
            "modes": summary,
            "return_vs_wrong": paired(flags("return"), flags("wrong")),
        },
    )
    print(arm, summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("enroll", *READERS))
    phase = cli.parse_args().phase
    enroll() if phase == "enroll" else run(phase)
