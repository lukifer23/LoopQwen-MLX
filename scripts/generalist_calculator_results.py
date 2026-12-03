"""Score emitted actions, ordinary answers and complete changed-and-stable exhibit groups."""

import argparse
import ast
import math
import re
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
from mlx_lm.tokenizer_utils import load

from loopqwen.calculator_tool import execute
from loopqwen.generalist_calculator import deliver
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_calculator_data import PANEL, PIN, REQUESTS, TRAIN
from scripts.generalist_calculator_fit import targets
from scripts.generalist_material import OUT, lines
from scripts.report_calculation_material import scalar

FOLDER = OUT / "calculator-learning"
PARENT = "preference-12031-2048-q8"
ACTORS = (
    "base",
    PARENT,
    "calculator-scalar-12031-2048-q8",
    "calculator-program-12031-2048-q8",
)


def numeric(text):
    try:
        return float(scalar(text))
    except (ValueError, ArithmeticError):
        return None


def correct(text, target, edited):
    value = numeric(text)
    return value is not None and math.isclose(
        value, float(target), rel_tol=1e-12, abs_tol=0.00005 if edited else 1e-9
    )


def rows_for(arm, split):
    folder = OUT / "generation" / split / "thinking/batch-8" / arm
    for p in sorted(folder.glob("*.json")):
        yield p, read(p)


def ordinary(arm):
    dest = OUT / "generation/development/thinking-calculator/batch-8" / arm
    methods = {
        str(p): digest(p)
        for p in (
            Path("loopqwen/generalist_calculator.py"),
            Path("loopqwen/calculator_tool.py"),
            Path("loopqwen/tool_session.py"),
        )
    }
    count = 0
    for p, b in rows_for(arm, "development"):
        out = dest / p.name
        ident = {
            **b["identity"],
            "raw_generation": digest(p),
            "calculator": methods,
            "protocol": "thinking-calculator",
        }
        count += len(b["rows"])
        if out.exists():
            if read(out)["identity"] != ident:
                raise ValueError("Derived answer inputs changed")
            continue
        start = time.perf_counter()
        for r in b["rows"]:
            r["assistant_visible"] = r["visible"]
            action = deliver(r["visible"], finished=not r["capped"])
            r["visible"] = action["answer"]
            r["action"] = action
        elapsed = time.perf_counter() - start
        save(
            out,
            {
                **b,
                "identity": ident,
                "device_batch_seconds": b["batch_seconds"],
                "cpu_delivery_seconds": elapsed,
                "batch_seconds": b["batch_seconds"] + elapsed,
            },
        )
    if count != 224:
        raise ValueError(f"Expected 224 original requests for {arm}")


def program_shape(steps):
    operands = []
    operations = []
    for s in steps:
        t = ast.parse(s, mode="eval")
        for node in ast.walk(t):
            if isinstance(node, ast.Constant):
                operands.append(str(Fraction(ast.get_source_segment(s, node))))
            elif isinstance(node, ast.BinOp):
                operations.append(type(node.op).__name__)
    return sorted(operands), sorted(operations)


def audit():
    pin = read(PIN)
    if (
        digest(PANEL) != pin["evaluation"]
        or digest(REQUESTS) != pin["requests"]
        or digest(TRAIN) != pin["training"]
    ):
        raise ValueError("Unregistered cohort")
    worlds = read(PANEL)["worlds"]
    flat = read(REQUESTS)
    if (
        len(worlds) != 64
        or len(flat) != 256
        or len({w["company"] for w in worlds}) != 64
    ):
        raise ValueError("Independent company enrollment failed")
    if {w["company"] for w in worlds} & set(pin["training_companies"]):
        raise ValueError("Shared training company")
    counts = Counter()
    for i, w in enumerate(worlds):
        docs = []
        answers = []
        last_correct = []
        for f, r in zip(w["forks"], flat[4 * i : 4 * i + 4], strict=True):
            doc, question = f["prompt"].rsplit("\n\n", 1)
            table = [x.split(" | ") for x in doc.splitlines()[1:]]
            if f["prompt"] != r["prompt"] or f["gold"] != r["gold"][0]:
                raise ValueError("Flat query differs")
            if not f["query"]:
                docs.append(table)
                if not correct(str(float(execute(f["steps"])[-1])), f["gold"], True):
                    raise ValueError("Arithmetic reference differs")
                answers.append(f["gold"])
            else:
                row, col = re.fullmatch(
                    r'What number appears in row "(.*)" under "(.*)"\?', question
                ).groups()
                value = next(l[table[0].index(col)] for l in table[1:] if l[0] == row)
                if not correct(value, f["gold"], False):
                    raise ValueError("Public cell selection failed")
                counts["lexical_lookup_correct"] += 1
            numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", doc)
            last_correct.append(correct(numbers[-1], f["gold"], not f["query"]))
        counts["last_number_correct"] += sum(last_correct)
        counts["last_number_complete"] += all(last_correct)
        different = [
            (x, y)
            for x, (a, b) in enumerate(zip(*docs, strict=True))
            for y, (u, v) in enumerate(zip(a, b, strict=True))
            if u != v
        ]
        if (
            different != [tuple(w["edit"]["cell"])]
            or answers[0] == answers[1]
            or w["forks"][1]["gold"] != w["forks"][3]["gold"]
        ):
            raise ValueError("Bad public edition fork")
    exposure = {}
    tok = load(local_snapshot())
    for mode in ("scalar", "program"):
        measures = Counter()
        for r in lines(TRAIN):
            a, pos, weights, nw = targets(r, mode)
            if (
                len(pos) != len(weights)
                or min(pos) < 0
                or max(pos) >= len(a)
                or not math.isclose(sum(weights), 1)
            ):
                raise ValueError("Incorrect selected vocabulary positions")
            measures["work_targets"] += nw
            measures["answer_targets"] += len(pos) - nw
            measures["tokens"] += len(r["p"]) + len(a)
            measures["examples"] += 1
            if r.get("steps"):
                visible = (
                    tok.decode(a)
                    .partition("</think>")[2]
                    .removesuffix("<|im_end|>")
                    .strip()
                )
                result = deliver(visible, finished=True)
                if not correct(result["answer"], r["gold"], True):
                    raise ValueError("Teacher action does not deliver its target")
                measures["verified_numeric_targets"] += 1
        exposure[mode] = measures
    save(
        FOLDER / "qualification.json",
        {
            "pin": digest(PIN),
            "worlds": 64,
            "requests": 256,
            "one_cell_edits_checked": 64,
            "reference_actions_and_lookups": 256,
            "public_lookup_correct": counts["lexical_lookup_correct"],
            "public_lookup_abstained": 128,
            "public_lookup_complete_groups": 0,
            "last_number_correct": counts["last_number_correct"],
            "last_number_complete": counts["last_number_complete"],
            "fit_exposure": exposure,
        },
    )
    print(dict(counts), exposure)


def exhibits(arm):
    pin = read(PIN)
    if digest(PANEL) != pin["evaluation"] or read(FOLDER / "qualification.json")[
        "pin"
    ] != digest(PIN):
        raise ValueError("Exhibit qualification changed")
    worlds = read(PANEL)["worlds"]
    batches = list(rows_for(arm, "calculator-exhibits"))
    generated = [r for _, b in batches for r in b["rows"]]
    ordered = read(REQUESTS)
    if (
        len(ordered) != 256
        or [r["id"] for r in generated] != [r["id"] for r in ordered]
        or any(b["identity"]["cohort"] != pin["requests"] for _, b in batches)
    ):
        raise ValueError("Incomplete or unmatched native exhibit runs")
    rows = []
    counts = Counter()
    complete = {}
    plain = {}
    cpu_seconds = 0.0
    for i, w in enumerate(worlds):
        flags = []
        raw_flags = []
        for f, r in zip(w["forks"], generated[4 * i : 4 * i + 4], strict=True):
            start = time.perf_counter()
            action = deliver(r["visible"], finished=not r["capped"])
            cpu_seconds += time.perf_counter() - start
            hit = correct(action["answer"], f["gold"], not f["query"])
            before = correct(r["visible"], f["gold"], not f["query"])
            shape = None
            if action["status"] == "executed" and f["steps"]:
                x, y = program_shape(action["steps"]), program_shape(f["steps"])
                shape = {
                    "literal_multiset": x[0] == y[0],
                    "binary_operator_multiset": x[1] == y[1],
                }
            flags.append(hit)
            raw_flags.append(before)
            counts[action["status"]] += 1
            counts["capped"] += r["capped"]
            counts["stable_correct" if f["query"] else "affected_correct"] += hit
            rows.append(
                {
                    "id": r["id"],
                    "company": w["company"],
                    "gold": f["gold"],
                    "assistant_visible": r["visible"],
                    "delivery": action,
                    "diagnostic": shape,
                    "correct": hit,
                    "raw_scalar_correct": before,
                }
            )
        complete[w["company"]] = all(flags)
        plain[w["company"]] = all(raw_flags)
    save(
        FOLDER / "exhibits" / (arm + ".json"),
        {
            "cohort": pin["evaluation"],
            "raw": {str(p): digest(p) for p, _ in batches},
            "native_service_seconds": sum(b["batch_seconds"] for _, b in batches),
            "cpu_delivery_seconds": cpu_seconds,
            "service_plus_delivery_seconds": sum(b["batch_seconds"] for _, b in batches)
            + cpu_seconds,
            "counts": counts,
            "complete": complete,
            "plain_complete": plain,
            "rows": rows,
        },
    )
    print(arm, sum(complete.values()), dict(counts))


def paired(a, b):
    if a.keys() != b.keys():
        raise ValueError("Worlds differ")
    d = np.array([int(a[k]) - int(b[k]) for k in sorted(a)])
    interval = np.quantile(
        np.random.default_rng(42019).choice(d, (20000, len(d))).mean(1), [0.025, 0.975]
    ).tolist()
    return {
        "gain": float(d.mean()),
        "interval": interval,
        "rescues": int((d > 0).sum()),
        "spoils": int((d < 0).sum()),
        "both_wrong": sum(not a[k] and not b[k] for k in a),
        "both_correct": sum(a[k] and b[k] for k in a),
    }


def report():
    rec = {a: read(FOLDER / "exhibits" / (a + ".json")) for a in ACTORS}
    arm = ACTORS[-1]
    effects = {a: paired(rec[arm]["complete"], rec[a]["complete"]) for a in ACTORS[:-1]}
    effects["same_weights_without_execution"] = paired(
        rec[arm]["complete"], rec[arm]["plain_complete"]
    )
    lang = read(
        OUT
        / "comparison/development/thinking-calculator"
        / (arm + "-vs-" + PARENT + ".json")
    )
    retention = read(OUT / "retention-effects" / (arm + "-vs-base.json"))
    ordinary_ok = all(lang[k]["interval"][0] > -0.03 for k in ("primary", "screen"))
    transfer_ok = all(
        effects[a]["gain"] >= 0.05 and effects[a]["interval"][0] > 0
        for a in (PARENT, ACTORS[-2])
    )
    retained = all(x["nll_penalty"] <= 0.10 for x in retention["measurements"].values())
    save(
        FOLDER / "result.json",
        {
            "exhibit_counts": {a: sum(r["complete"].values()) for a, r in rec.items()},
            "effects": effects,
            "procedural_threshold": transfer_ok,
            "ordinary_noninferiority": ordinary_ok,
            "retention": retained,
            "qualifies_for_broad_replication_checks": bool(
                ordinary_ok and transfer_ok and retained
            ),
            "scope": "Development screen. Any broader claim still requires independent seeds, ordinary Base comparisons at both allowances, held-domain outcomes and actual deployment costs.",
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "phase", choices=["qualification", "exhibits", "ordinary", "report"]
    )
    cli.add_argument("--arm", choices=ACTORS)
    a = cli.parse_args()
    if a.phase == "qualification":
        audit()
    elif a.phase == "report":
        report()
    elif a.arm is None:
        cli.error("Reader required for this phase")
    elif a.phase == "ordinary":
        ordinary(a.arm)
    else:
        exhibits(a.arm)
