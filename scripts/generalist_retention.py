"""Measure raw language modeling and answer discrimination without chat formatting."""

import argparse
import time
from collections import Counter
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.tokenizer_utils import load

from loopqwen.episodic import project
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_evaluate import (
    PROCEDURE_EXACT,
    PROCEDURE_TRANSFER,
    SUPERVISED_REPLICA,
    WEIGHT_AVERAGE,
    load_arm,
)
from scripts.generalist_fit import BUDGET
from scripts.generalist_material import DATA, EXT, OUT, ROOT
from scripts.middle_depth_budget import worker


def build():
    tok = load(local_snapshot())
    rows = []
    sources = {}
    files = sorted((EXT / "source-balanced/test").glob("*.txt")) + sorted(
        (EXT / "selective-prose").glob("*.rst")
    )
    for path in files:
        text = path.read_text()
        sources[str(path)] = digest(path)
        # Four widely separated offsets per independent book or documentation chapter.
        for loc in (0.13, 0.31, 0.58, 0.77):
            start = text.find(" ", int(len(text) * loc)) + 1
            ids = tok.encode(text[start : start + 3000])
            rows.append(
                dict(
                    family="books" if path.suffix == ".txt" else "documentation",
                    id=f"{path.name}/{loc}",
                    group=path.name,
                    p=ids[:96],
                    answers=[ids[96:160]],
                )
            )
    qpath = Path("data/standard-five/requests.json")
    goldpath = Path("docs/measurements/middle-depth/standard-five/base-grades.json")
    grade = {r["key"]: r["gold"] for r in read(goldpath)}
    sources[str(qpath)] = digest(qpath)
    sources[str(goldpath)] = digest(goldpath)
    for q in read(qpath):
        ps = []
        answers = []
        for context, ending in q["requests"]:
            p = tok.encode(context.rstrip(), add_special_tokens=False)
            seq = tok.encode(context + ending, add_special_tokens=False)
            if seq[: len(p)] != p or not seq[len(p) :]:
                raise ValueError(q["key"])
            ps.append(p)
            answers.append(seq[len(p) :])
        rows.append(
            dict(
                family=q["key"].split("/")[0],
                group=q["key"],
                id=q["key"],
                prefixes=ps,
                answers=answers,
                lengths=[len(x[1].strip()) for x in q["requests"]],
                gold=grade[q["key"]],
            )
        )
    dest = DATA / "retention.json"
    save(dest, rows)
    save(
        ROOT / "retention.json",
        dict(
            sources=sources,
            sha256=digest(dest),
            counts=dict(Counter(r["family"] for r in rows)),
            design="Four 64-token continuations per unseen book/chapter. Raw continuation and five pre-existing open discrimination panels independent of the chat turn scorer. Standard-five harness requests, length-normalized and raw scores both stored.",
        ),
    )
    print(len(rows))


def frozen_digest(arm, target):
    replica_receipts = {
        "seed-28019-3072-q8": OUT / "replication/supervised-28019-retention.json",
        "preference-28019-2048-q8": OUT / "replication/selected-28019.json",
    }
    replica = replica_receipts.get(arm)
    if replica is not None and replica.exists():
        return read(replica)["measurement_hashes"][str(target)]
    selection = OUT / "selection/12031.json"
    if not selection.exists():
        return None
    if arm == "base":
        receipt = OUT / "selection/retention-requalification.json"
        return read(receipt)["base"]["rerun"] if receipt.exists() else None
    for candidate in read(selection)["arms"]:
        if candidate["arm"] == arm and "measurement_hashes" in candidate:
            return candidate["measurement_hashes"][str(target)]
    return None


def run(arm, repeat=False):
    data = DATA / "retention.json"
    if digest(data) != read(ROOT / "retention.json")["sha256"]:
        raise ValueError(data)
    target = OUT / "retention" / (arm + ".json")
    expected = frozen_digest(arm, target)
    if expected is not None and not repeat:
        if not target.is_file() or digest(target) != expected:
            raise ValueError("Retention receipt differs from the frozen measurement")
        print("Verified frozen retention", arm, expected)
        return
    if repeat:
        target = OUT / "retention-repeat" / (arm + ".json")
    ledger, limits = OUT, BUDGET
    budget = SUPERVISED_REPLICA if arm == "seed-28019-3072-q8" else None
    if arm.startswith("modulation-"):
        from scripts.generalist_modulation_fit import evaluation

        ledger, limits, budget = evaluation(arm, "retention", "likelihood")
    if arm.startswith("revision-") and "-12031-" in arm:
        budget = ("generalist-verified-revision-first-eval", 2000)
    if arm.startswith("procedure-exact-"):
        budget = PROCEDURE_EXACT
    if arm.startswith("procedure-transfer-"):
        budget = PROCEDURE_TRANSFER
    if arm.startswith("average-"):
        budget = WEIGHT_AVERAGE
    if arm.startswith("scale-"):
        from scripts.generalist_service_scale_fit import ARMS, DESIGN, EVAL, PIN

        if arm not in ARMS or read(PIN)["design"] != digest(DESIGN):
            raise ValueError("Different scale-study retention protocol")
        budget=EVAL
    if arm.startswith("operand-"):
        from scripts.generalist_operand_data import ARMS, DESIGN, EVAL, PIN

        if arm not in ARMS or read(PIN)["design"] != digest(DESIGN):
            raise ValueError("Changed operand alignment retention protocol")
        budget = EVAL
    if arm.startswith("preserved-"):
        from scripts.generalist_decision_teacher import ARMS, DESIGN, EVAL, PIN

        if arm not in ARMS or read(PIN)["design"] != digest(DESIGN):
            raise ValueError("Different decision distillation retention protocol")
        budget = EVAL
    if arm.startswith("nonfiction-"):
        from scripts.generalist_technical_rehearsal import ARMS, DESIGN, LIMIT, PIN

        if arm not in ARMS.values() or read(PIN)["design"] != digest(DESIGN):
            raise ValueError("Different technical rehearsal release")
        budget = LIMIT
    if arm == "prose-repair-48109-512-q8":
        from scripts.generalist_prose_repair import EVAL_LIMIT

        budget = EVAL_LIMIT
    if arm == "dose-table-37003-half-q8":
        from scripts.generalist_filing_dose import LIMIT

        budget = LIMIT
    if arm.startswith("calculator-"):
        from scripts.generalist_calculator_fit import EVAL_BUDGET

        budget = EVAL_BUDGET
    if arm.startswith("grounded-"):
        from scripts.generalist_grounded_work import EVAL_BUDGET

        budget = EVAL_BUDGET
    if arm.startswith("filing-"):
        from scripts.generalist_filing_fit import ARMS, EVAL_LIMIT

        if arm not in ARMS:
            raise ValueError("Unexpected filing release")
        budget = EVAL_LIMIT
    if arm.startswith("rehearsal-"):
        from scripts.generalist_rehearsal_repeat import ARM, EVAL_LIMIT

        if arm != ARM:
            raise ValueError("Unexpected rehearsal release")
        budget = EVAL_LIMIT
    if arm.startswith("anchor-"):
        from scripts.generalist_anchor_data import EVAL_LIMIT

        budget = EVAL_LIMIT
    if arm.startswith("delivery-"):
        from scripts.generalist_delivery_fit import EVAL_LIMIT

        budget = EVAL_LIMIT
    with worker(
        "eval", "retention-" + arm, root=ledger, budgets=limits, group_budget=budget
    ) as guard:
        model, _, identity, bits, recurrent = load_arm(arm)
        results = []
        for row in read(data):
            scores = []
            contexts = row.get("prefixes") or [row["p"]]
            seq = [p + a[:-1] for p, a in zip(contexts, row["answers"], strict=True)]
            width = max(map(len, seq))
            begin = time.monotonic()
            x = mx.array([s + [0] * (width - len(s)) for s in seq])
            h = model.hidden(x) if recurrent else model.model(x)
            head = model.text if recurrent else model
            for i, (p, a) in enumerate(zip(contexts, row["answers"], strict=True)):
                logits = project(head, h[i, len(p) - 1 : len(p) - 1 + len(a)]).astype(
                    mx.float32
                )
                scores.append(
                    -float(nn.losses.cross_entropy(logits, mx.array(a)).sum())
                )
            result = dict(
                family=row["family"],
                id=row["id"],
                group=row["group"],
                ll=scores,
                tokens=[len(a) for a in row["answers"]],
                seconds=time.monotonic() - begin,
            )
            if "gold" in row:
                norm = [s / max(1, l) for s, l in zip(scores, row["lengths"])]
                values = scores if row["family"] == "winogrande" else norm
                result.update(
                    gold=row["gold"],
                    correct=max(range(len(values)), key=values.__getitem__)
                    == row["gold"],
                    normalized=norm,
                )
            results.append(result)
            guard()
        summary = {}
        for domain in sorted({r["family"] for r in results}):
            rs = [r for r in results if r["family"] == domain]
            summary[domain] = dict(
                n=len(rs),
                groups=len({r["group"] for r in rs}),
                correct=sum(r["correct"] for r in rs) if "correct" in rs[0] else None,
                nll=-sum(r["ll"][0] for r in rs) / sum(r["tokens"][0] for r in rs)
                if "correct" not in rs[0]
                else None,
            )
        save(
            target,
            dict(weights=identity, bits=bits or 16, summary=summary, rows=results),
        )
        print(arm, summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument(
        "--repeat",
        action="store_true",
        help="Remeasure in a separate receipt without changing frozen evidence",
    )
    a = p.parse_args()
    build() if a.arm == "build" else run(a.arm, a.repeat)
