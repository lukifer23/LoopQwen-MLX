"""Measure the same causal operand-location objective at frozen deployment weights."""

import argparse
import math
from collections import Counter, defaultdict

import mlx.core as mx
from transformers import AutoTokenizer

from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_evaluate import load_arm
from scripts.generalist_fit import BUDGET
from scripts.generalist_material import DATA, EXT, OUT, ROOT, lines
from scripts.generalist_operand_data import ARMS, EVAL, FOLDER, SOURCE, TRAIN, example
from scripts.generalist_operand_fit import alignment
from scripts.generalist_school_programs import linked
from scripts.middle_depth_budget import worker

PROBE = FOLDER / "probe"
DESIGN = ROOT / "operand-probe.md"
PIN = DESIGN.with_suffix(".json")
PUBLIC = PROBE / "development-labels.json"
READERS = (SOURCE.stem + "-q8", *ARMS)


def build():
    original = {
        r["question"]: r["answer"] for r in lines(EXT / "gsm-test-official.jsonl")
    }
    tok = AutoTokenizer.from_pretrained(local_snapshot(), local_files_only=True)
    accepted = []
    rejected = {}
    train = read(TRAIN)
    old = {tuple(r["compact"]) for r in train}
    for r in read(DATA / "development.json"):
        if r["family"] != "grade-school-math":
            continue
        try:
            question = r["prompt"]
            annotation = linked(question, original[question])
            rr = example(
                tok, {"source_id": r["id"], "p": r["prompt_ids"]}, question, annotation
            )
            if not rr["uses"]:
                raise ValueError("No selectable operand")
        except (ValueError, SyntaxError, ArithmeticError) as e:
            rejected[r["id"]] = str(e)
            continue
        if tuple(rr["compact"]) in old:
            raise ValueError("Probe appeared in fit")
        accepted.append(rr)
    if len(accepted) + len(rejected) != 32:
        raise ValueError("Changed school panel")
    save(PUBLIC, accepted)
    save(
        PIN,
        {
            "design": digest(DESIGN),
            "training": digest(TRAIN),
            "labels": digest(PUBLIC),
            "development": len(accepted),
            "rejected": rejected,
            "sources": digest(EXT / "gsm-test-official.jsonl"),
            "dev_cohort": digest(DATA / "development.json"),
        },
    )
    print(len(accepted), Counter(rejected.values()))


def run(arm):
    pin = read(PIN)
    if (pin["design"], pin["training"], pin["labels"]) != (
        digest(DESIGN),
        digest(TRAIN),
        digest(PUBLIC),
    ):
        raise ValueError("Changed diagnostic")
    raw = [("training", r) for r in read(TRAIN) if r.get("uses")] + [
        ("development", r) for r in read(PUBLIC)
    ]
    totals = defaultdict(Counter)
    with worker(
        "eval",
        "operand-probe-" + arm,
        root=OUT,
        budgets=BUDGET,
        group_budget=EVAL,
        additional_budget=("operand-location-probe", 125),
    ) as guard:
        model, _, identity, _, _ = load_arm(arm)
        ident = {"enrollment": digest(PIN), "weights": identity}
        for start in range(0, len(raw), 16):
            p = PROBE / arm / f"{start:04d}.json"
            if not p.is_file():
                guard()
                records = []
                for split, r in raw[start : start + 16]:
                    uses = r["uses"]
                    n = len(uses)
                    hidden = model.hidden(mx.array([r["compact"] + r["a"][:-1]]))[0]
                    ce, hit = alignment(
                        hidden,
                        mx.array(r["keys"]),
                        mx.array([u["at"] for u in uses]),
                        mx.array([u["positive"] for u in uses]),
                    )
                    chance = (
                        sum(sum(u["positive"]) / len(u["positive"]) for u in uses) / n
                    )
                    records.append(
                        {
                            "source": r["source"],
                            "split": split,
                            "n": n,
                            "ce": float(ce),
                            "correct": round(float(hit) * n),
                            "chance": chance,
                        }
                    )
                save(p, {"identity": ident, "rows": records})
            d = read(p)
            if d["identity"] != ident or [v["source"] for v in d["rows"]] != [
                r["source"] for _, r in raw[start : start + 16]
            ]:
                raise ValueError(p)
            for v in d["rows"]:
                a = totals[v["split"]]
                n = v["n"]
                a.update(
                    sources=1,
                    operands=n,
                    correct=v["correct"],
                    sum_ce=n * v["ce"],
                    sum_chance=n * v["chance"],
                    sum_source_hit=v["correct"] / n,
                )
    for v in totals.values():
        v["nll"] = v["sum_ce"] / v["operands"]
        v["accuracy"] = v["correct"] / v["operands"]
        v["source_accuracy"] = v["sum_source_hit"] / v["sources"]
        v["uniform_accuracy"] = v["sum_chance"] / v["operands"]
        if not math.isfinite(v["nll"]):
            raise ValueError(arm)
    save(PROBE / (arm + ".json"), {"identity": ident, "splits": totals})
    print(arm, totals, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("build", *READERS))
    phase = cli.parse_args().phase
    build() if phase == "build" else run(phase)
