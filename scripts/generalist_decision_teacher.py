"""Certify the pre-repair reader's actual answers on the matched training schedules."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import mlx.core as mx
from mlx_lm.generate import batch_generate

from loopqwen.calculation_evidence import program_shape
from loopqwen.episodic import project
from loopqwen.generalist_calculator import deliver
from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import correct, numeric
from scripts.generalist_evaluate import load_arm
from scripts.generalist_fit import BUDGET
from scripts.generalist_material import OUT, ROOT
from scripts.generalist_technical_rehearsal import PIN as PREVIOUS
from scripts.generalist_technical_rehearsal import SOURCE, path
from scripts.middle_depth_budget import worker

DESIGN = ROOT / "decision-distillation.md"
PIN = DESIGN.with_suffix(".json")
FOLDER = OUT / DESIGN.stem
SEEDS = (48109, 59117)
ARMS = tuple(f"preserved-{seed}-512-q8" for seed in SEEDS)
TEACHER = SOURCE.stem + "-q8"
LIMIT = ("decision-distillation-fit", 800)
EVAL = ("decision-distillation-eval", 1300)
ELIGIBLE = {
    "edited-report",
    "stable-cell",
    "worked-arithmetic",
    "report-arithmetic",
    "grounded-reading",
    "inference",
}
ARCHIVE = OUT / "calculator-learning/training-exhibits.json"


def key(row):
    return hashlib.sha256(
        json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def schedule(seed):
    return path("mixed-" + str(seed))


def enroll():
    previous = read(PREVIOUS)
    files = {}
    ids = None
    for seed in SEEDS:
        p = schedule(seed)
        if digest(p) != previous["schedules"]["mixed-" + str(seed)]["training"]:
            raise ValueError(p)
        files[str(p)] = digest(p)
        keys = sorted(key(r) for r in read(p))
        if len(set(keys)) != 512 or (ids is not None and ids != keys):
            raise ValueError("Unmatched hard-example multiset")
        ids = keys
    if (
        digest(SOURCE) != previous["parent"]
        or digest(ARCHIVE) != read(ROOT / "calculator-learning.json")["training_worlds"]
    ):
        raise ValueError("Parent or gold worlds changed")
    save(
        PIN,
        {
            "design": digest(DESIGN),
            "previous": digest(PREVIOUS),
            "schedules": files,
            "parent": digest(SOURCE),
            "worlds": digest(ARCHIVE),
            "teacher_code": digest(Path(__file__)),
            "fit_code": digest(Path("scripts/generalist_decision_fit.py")),
            "kl_code": digest(Path("loopqwen/research/distill_training.py")),
            "hard_position_code": digest(Path("scripts/generalist_delivery_fit.py")),
        },
    )


def checked():
    r = read(PIN)
    for p, sha in [
        (DESIGN, r["design"]),
        (PREVIOUS, r["previous"]),
        (SOURCE, r["parent"]),
        (ARCHIVE, r["worlds"]),
        (Path(__file__), r["teacher_code"]),
        (Path("scripts/generalist_decision_fit.py"), r["fit_code"]),
        (Path("loopqwen/research/distill_training.py"), r["kl_code"]),
        (Path("scripts/generalist_delivery_fit.py"), r["hard_position_code"]),
        *((Path(k), v) for k, v in r["schedules"].items()),
    ]:
        if digest(p) != sha:
            raise ValueError(p)
    return r


def certificate(row, action, gold, text):
    if action["status"] == "invalid" or not text.strip():
        return False, "missing or invalid action"
    family = row["family"]
    if family in {"edited-report", "stable-cell"}:
        if not correct(action["answer"], gold["gold"], family == "edited-report"):
            return False, "wrong numerical answer"
        if family == "edited-report":
            if action["status"] != "executed":
                return False, "no executable calculation"
            if program_shape(action["steps"]) != program_shape(gold["steps"]):
                return False, "source operands or operations differ"
        return (
            True,
            "executed source reference" if family == "edited-report" else "source cell",
        )
    visible = action["answer"].strip()
    if family in {"worked-arithmetic", "report-arithmetic"}:
        if visible.endswith("%") != gold.endswith("%"):
            return False, "unit differs"
        target = numeric(gold.removesuffix("%"))
        if target is not None and correct(visible.removesuffix("%"), target, False):
            return True, "numeric training label"
    normalize = lambda s: " ".join(s.casefold().split())
    ok = normalize(visible) == normalize(gold)
    return ok, "exact training label" if ok else "wrong training answer"


def spread(start, end, cap):
    n = end - start
    if n <= cap:
        return list(range(start, end))
    return [start + i * (n - 1) // (cap - 1) for i in range(cap)]


def teacher():
    checked()
    rows = [r for r in read(schedule(SEEDS[0])) if r["family"] in ELIGIBLE]
    worlds = {
        (w["id"], f["edition"], f["query"]): f
        for w in read(ARCHIVE)["worlds"]
        for f in w["forks"]
    }
    if len(rows) != 192:
        raise ValueError("Unexpected teacher enrollment")
    packs = {}
    counts = Counter()
    reasons = Counter()
    npositions = agree = 0
    complete = {}
    with worker(
        "fit",
        "decision-distillation-teacher",
        root=OUT,
        budgets=BUDGET,
        group_budget=LIMIT,
    ) as guard:
        model, tok, identity, _, _ = load_arm(TEACHER)
        if identity != digest(SOURCE):
            raise ValueError("Different teacher weights")
        tok.eos_token_ids = [248044, 248046]
        for start in range(0, len(rows), 8):
            pack = FOLDER / "teacher" / f"{start:04d}.json"
            group = rows[start : start + 8]
            if not pack.exists():
                guard()
                mx.synchronize()
                begin = time.monotonic()
                generated = batch_generate(
                    model,
                    tok,
                    [r["compact"] for r in group],
                    max_tokens=[192] * len(group),
                    return_token_ids=True,
                    prefill_batch_size=4,
                    completion_batch_size=8,
                    prefill_step_size=192,
                )
                mx.synchronize()
                seconds = time.monotonic() - begin
                entries = []
                for r, ids in zip(group, generated.token_ids, strict=True):
                    ids = list(map(int, ids))
                    text = tok.decode(ids).partition("</think>")[2].strip()
                    finished = len(ids) < 192
                    action = deliver(text, finished=finished)
                    fork = (r["source"], r.get("edition"), r.get("query"))
                    gold = (
                        worlds[fork]
                        if r["family"] in {"edited-report", "stable-cell"}
                        else tok.decode(r["a"])
                        .partition("</think>")[2]
                        .removesuffix("<|im_end|>")
                        .strip()
                    )
                    ok, reason = (
                        certificate(r, action, gold, text)
                        if finished and 248069 in ids
                        else (False, "capped or incomplete thought")
                    )
                    e = {
                        "key": key(r),
                        "family": r["family"],
                        "source": r["source"],
                        "edition": r.get("edition"),
                        "query": r.get("query"),
                        "tokens": ids,
                        "text": tok.decode(ids),
                        "answer": action,
                        "gold": gold["gold"] if isinstance(gold, dict) else gold,
                        "accepted": ok,
                        "reason": reason,
                    }
                    if ok:
                        cut = ids.index(248069)
                        pos = spread(0, cut, 8) + spread(cut, len(ids), 24)
                        p = r["compact"]
                        x = mx.array([p + ids[:-1]])
                        at = mx.array([len(p) - 1 + i for i in pos])
                        logits = project(model.text, model.hidden(x)[0, at]).astype(
                            mx.float32
                        )
                        top = mx.argpartition(-logits, 7, axis=-1)[:, :8]
                        probs = mx.exp(
                            mx.take_along_axis(logits, top, axis=-1)
                            - mx.logsumexp(logits, axis=-1, keepdims=True)
                        )
                        e.update(
                            positions=pos,
                            top=top.tolist(),
                            mass=probs.tolist(),
                            matched=int(
                                (
                                    mx.argmax(logits, axis=-1)
                                    == mx.array([ids[i] for i in pos])
                                )
                                .sum()
                                .item()
                            ),
                        )
                    entries.append(e)
                save(
                    pack,
                    {
                        "enrollment": digest(PIN),
                        "native_decode_seconds": seconds,
                        "rows": entries,
                    },
                )
            data = read(pack)
            if data["enrollment"] != digest(PIN) or [
                v["key"] for v in data["rows"]
            ] != [key(r) for r in group]:
                raise ValueError(pack)
            packs[str(pack)] = digest(pack)
            for e in data["rows"]:
                counts[e["family"]] += int(e["accepted"])
                reasons[e["reason"]] += 1
                npositions += len(e.get("positions", []))
                agree += e.get("matched", 0)
                if e["edition"] is not None:
                    complete.setdefault(e["source"], []).append(e["accepted"])
            print(start + 8, sum(counts.values()), flush=True)
    if (
        len(complete) != 32
        or any(len(v) != 4 for v in complete.values())
        or not npositions
    ):
        raise ValueError("Incomplete teacher coverage")
    save(
        FOLDER / "teacher.json",
        {
            "enrollment": digest(PIN),
            "packs": packs,
            "requests": len(rows),
            "accepted": counts,
            "reasons": reasons,
            "positions": npositions,
            "greedy_agreement": agree,
            "complete_worlds": sum(all(v) for v in complete.values()),
            "worlds": len(complete),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("enroll", "teacher"))
    phase = parser.parse_args().phase
    enroll() if phase == "enroll" else teacher()
