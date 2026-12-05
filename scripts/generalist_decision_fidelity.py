"""Diagnose on-trajectory imitation and free execution on the exact training prompts."""

import argparse
import time
from collections import defaultdict

import mlx.core as mx
from mlx_lm.generate import batch_generate

from loopqwen.generalist_calculator import deliver
from loopqwen.io import digest, read, save
from scripts.generalist_decision_fit import soft_loss
from scripts.generalist_decision_results import HARD
from scripts.generalist_decision_teacher import (
    ARCHIVE,
    ARMS,
    ELIGIBLE,
    EVAL,
    FOLDER,
    SEEDS,
    certificate,
    checked,
    key,
    schedule,
)
from scripts.generalist_evaluate import load_arm
from scripts.generalist_fit import BUDGET
from scripts.generalist_material import OUT, ROOT
from scripts.middle_depth_budget import worker


def run(arm):
    checked()
    reference = FOLDER / "teacher.json"
    rows = [r for r in read(schedule(SEEDS[0])) if r["family"] in ELIGIBLE]
    golds = {
        (w["id"], f["edition"], f["query"]): f
        for w in read(ARCHIVE)["worlds"]
        for f in w["forks"]
    }
    output = FOLDER / "fidelity" / arm
    family = defaultdict(lambda: defaultdict(float))
    complete = defaultdict(list)
    packs = {}
    with worker(
        "eval",
        "decision-fidelity-" + arm,
        root=OUT,
        budgets=BUDGET,
        group_budget=EVAL,
        additional_budget=("decision-training-fidelity", 280),
    ) as guard:
        model, tok, identity, _, _ = load_arm(arm)
        tok.eos_token_ids = [248044, 248046]
        proof = {
            "model": identity,
            "teacher": digest(reference),
            "protocol": digest(ROOT / "decision-fidelity.md"),
        }
        for start in range(0, len(rows), 8):
            target = output / f"{start:04d}.json"
            ref = FOLDER / "teacher" / target.name
            if digest(ref) != read(reference)["packs"][str(ref)]:
                raise ValueError(ref)
            group = rows[start : start + 8]
            refs = read(ref)["rows"]
            if [key(r) for r in group] != [r["key"] for r in refs]:
                raise ValueError("Training prompt order changed")
            if not target.is_file():
                guard()
                mx.synchronize()
                begin = time.monotonic()
                output_ids = batch_generate(
                    model,
                    tok,
                    [r["compact"] for r in group],
                    max_tokens=[192] * len(group),
                    return_token_ids=True,
                    prefill_batch_size=4,
                    completion_batch_size=8,
                    prefill_step_size=192,
                ).token_ids
                mx.synchronize()
                seconds = time.monotonic() - begin
                replies = []
                for r, t, ids in zip(group, refs, output_ids, strict=True):
                    ids = list(map(int, ids))
                    text = tok.decode(ids)
                    final = text.partition("</think>")[2].strip()
                    action = deliver(final, finished=len(ids) < 192)
                    gold = (
                        golds[(r["source"], r["edition"], r["query"])]
                        if t["edition"] is not None
                        else t["gold"]
                    )
                    ok, reason = (
                        certificate(r, action, gold, final)
                        if len(ids) < 192 and 248069 in ids
                        else (False, "capped or incomplete thought")
                    )
                    kl = None
                    if t["accepted"]:
                        p = r["compact"]
                        kl = float(
                            soft_loss(
                                model,
                                mx.array([p + t["tokens"][:-1]]),
                                mx.array([len(p) - 1 + i for i in t["positions"]]),
                                mx.array(t["top"]),
                                mx.array(t["mass"], dtype=mx.float32),
                            )
                        )
                    replies.append(
                        {
                            "key": t["key"],
                            "tokens": ids,
                            "text": text,
                            "action": action,
                            "accepted": ok,
                            "reason": reason,
                            "kl": kl,
                        }
                    )
                save(
                    target,
                    {
                        "identity": proof,
                        "native_decode_seconds": seconds,
                        "rows": replies,
                    },
                )
            record = read(target)
            if record["identity"] != proof:
                raise ValueError(target)
            for t, e in zip(refs, record["rows"], strict=True):
                if e["key"] != t["key"]:
                    raise ValueError(target)
                for label in (t["family"], "all"):
                    f = family[label]
                    condition = "certified" if t["accepted"] else "rejected"
                    f[condition] += 1
                    f[condition + "_correct"] += e["accepted"]
                    if t["accepted"]:
                        n = len(t["positions"])
                        f["positions"] += n
                        f["sum_kl"] += n * e["kl"]
                if t["edition"] is not None:
                    complete[t["source"]].append(e["accepted"])
            packs[str(target)] = digest(target)
    if (
        family["all"]["certified"] != 155
        or len(complete) != 32
        or any(len(v) != 4 for v in complete.values())
    ):
        raise ValueError("Incomplete training diagnostic")
    for f in family.values():
        f["mean_kl"] = f["sum_kl"] / f["positions"] if f["positions"] else None
    summary = {
        "identity": proof,
        "packs": packs,
        "families": family,
        "complete": {k: all(v) for k, v in complete.items()},
    }
    save(output.with_suffix(".json"), summary)
    print(arm, family["all"], sum(summary["complete"].values()), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=(*ARMS, *HARD))
    run(cli.parse_args().arm)
