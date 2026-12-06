"""Score emitted actions, ordinary answers and complete changed-and-stable exhibit groups."""

import argparse
import hashlib
import json
import math
import operator
import re
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
from mlx_lm.tokenizer_utils import load

from loopqwen.calculation_evidence import program_shape
from loopqwen.calculator_tool import execute
from loopqwen.exhibit_retrieval import public_lookup
from loopqwen.generalist_calculator import deliver
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_calculator_data import (
    PANEL,
    PIN,
    QUESTION_REVIEW,
    REQUESTS,
    TRAIN,
)
from scripts.generalist_calculator_fit import targets
from scripts.generalist_material import EXT, OUT, lines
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


def rows_for(arm, split, protocol="thinking"):
    folder = OUT / "generation" / split / protocol / "batch-8" / arm
    for p in sorted(folder.glob("*.json")):
        yield p, read(p)


def ordinary(arm, protocol="thinking"):
    dest = OUT / "generation/development" / (protocol + "-calculator") / "batch-8" / arm
    methods = {
        str(p): digest(p)
        for p in (
            Path("loopqwen/generalist_calculator.py"),
            Path("loopqwen/calculator_tool.py"),
            Path("loopqwen/tool_session.py"),
        )
    }
    count = 0
    for p, b in rows_for(arm, "development", protocol):
        out = dest / p.name
        ident = {
            **b["identity"],
            "raw_generation": digest(p),
            "calculator": methods,
            "protocol": protocol + "-calculator",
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


def verify_published_exhibit(world, source):
    """Rebind the publication's operands to the two printed exhibits, without generated steps."""
    qa = source["qa"]
    tables = []
    for edition in (0, 1):
        forks = world["forks"][2 * edition : 2 * edition + 2]
        bodies = [f["prompt"].rsplit("\n\n", 1)[0] for f in forks]
        if bodies[0] != bodies[1] or [(f["edition"], f["query"]) for f in forks] != [
            (edition, 0),
            (edition, 1),
        ]:
            raise ValueError("Independent forks did not receive the same edition")
        tables.append([s.split(" | ") for s in bodies[0].splitlines()[1:]])
    if tables[0] != source["table"] or world["expert_program"] != qa["program"]:
        raise ValueError("Original exhibit or program differs from the publisher")
    diff = [
        (i, j)
        for i, (a, b) in enumerate(zip(*tables, strict=True))
        for j, (u, v) in enumerate(zip(a, b, strict=True))
        if u != v
    ]
    if diff != [tuple(world["edit"]["cell"])]:
        raise ValueError("Wrong number or position of amended cells")
    original, revised = world["forks"][::2]
    if (
        original["prompt"].rsplit("\n\n", 1)[1]
        != revised["prompt"].rsplit("\n\n", 1)[1]
    ):
        raise ValueError("The question changed across editions")
    locations = {}
    for key in qa["gold_inds"]:
        row = int(key.removeprefix("table_"))
        for col, cell in enumerate(tables[0][row][1:], 1):
            if "%" in cell:
                continue
            try:
                value = Fraction(scalar(cell))
            except ValueError:
                continue
            locations.setdefault(value, []).append((row, col))
    ops = {
        "add": operator.add,
        "subtract": operator.sub,
        "divide": operator.truediv,
        "multiply": operator.mul,
    }
    procedures = qa["program"].split("), ")
    answers = []
    used = set()
    for table in tables:
        registers = []
        for call in procedures:
            name, operands = call.rstrip(")").split("(")
            args = []
            for arg in operands.split(", "):
                if arg.startswith("#"):
                    args.append(registers[int(arg[1:])])
                elif arg.startswith("const_"):
                    args.append(Fraction(arg[6:].replace("m", "-")))
                else:
                    [(row, col)] = locations[Fraction(arg.replace(",", ""))]
                    args.append(Fraction(scalar(table[row][col])))
                    used.add((row, col))
            registers.append(ops[name](*args))
        answers.append(registers[-1])
    if diff[0] not in used or not math.isclose(
        float(answers[0]), float(qa["exe_ans"]), rel_tol=1e-6, abs_tol=2e-5
    ):
        raise ValueError("Amendment misses evidence or original execution differs")
    reported = scalar(qa["answer"])
    tolerance = Fraction(1, 2 * 10 ** max(0, -reported.as_tuple().exponent))
    scale = 1
    if abs(answers[0] - Fraction(reported)) > tolerance:
        if (
            "%" not in str(qa["answer"])
            or abs(100 * answers[0] - Fraction(reported)) > tolerance
        ):
            raise ValueError("Public execution and publication magnitude differ")
        scale = 100
    for answer, fork in zip(answers, (original, revised), strict=True):
        if not math.isclose(
            float(scale * answer), float(fork["gold"]), rel_tol=1e-14, abs_tol=1e-14
        ):
            raise ValueError("Source-grounded arithmetic differs from the target")
    stable = []
    for table, f in zip(tables, world["forks"][1::2], strict=True):
        row_name, col_name = re.fullmatch(
            r'What number appears in row "(.*)" under "(.*)"\?',
            f["prompt"].rsplit("\n\n", 1)[1],
        ).groups()
        [row] = [r for r in table[1:] if r[0] == row_name]
        [col] = [j for j, name in enumerate(table[0]) if name == col_name]
        value = scalar(row[col])
        if value != scalar(f["gold"]):
            raise ValueError("Public lookup differs from the target")
        stable.append(value)
    if answers[0] == answers[1] or stable[0] != stable[1]:
        raise ValueError("The edition failed the changed or stable control")
    return len(used)


def initial_panel_digest(worlds, review):
    # Reconstruct every original byte to verify that wording was the sole panel intervention.
    initial = json.loads(json.dumps(worlds))
    for w in initial:
        if w.pop("question_origin", None):
            item = review[w["id"]]
            for f in w["forks"][::2]:
                doc, question = f["prompt"].rsplit("\n\n", 1)
                if not question.startswith(item["question"]):
                    raise ValueError("Revised question differs from its review")
                f["prompt"] = (
                    doc
                    + "\n\n"
                    + item["source_question"]
                    + question[len(item["question"]) :]
                )
    encoded = (
        json.dumps({"worlds": initial}, indent=2, allow_nan=False) + "\n"
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def audit():
    pin = read(PIN)
    if (
        digest(PANEL) != pin["evaluation"]
        or digest(REQUESTS) != pin["requests"]
        or digest(TRAIN) != pin["training"]
    ):
        raise ValueError("Unregistered cohort")
    worlds = read(PANEL)["worlds"]
    review = read(QUESTION_REVIEW)
    prior_sha = initial_panel_digest(worlds, review)
    if prior_sha != "db430eaf4f611e8153b71340ad41d17dd28e0aa0cebc1300927154a3cbe06397":
        raise ValueError("The wording amendment altered the enrolled worlds or answers")
    train_worlds = FOLDER / "training-exhibits.json"
    source_path = EXT / "finqa/train.json"
    if (
        digest(train_worlds) != pin["training_worlds"]
        or digest(source_path) != pin["sources"][str(source_path)]
    ):
        raise ValueError("Exhibit source identity differs")
    sources = {s["id"]: s for s in read(source_path)}
    bindings = {}
    for split, items in (
        ("fitting", read(train_worlds)["worlds"]),
        ("evaluation", worlds),
    ):
        bindings[split] = {
            "worlds": len(items),
            "source_operands": sum(
                verify_published_exhibit(w, sources[w["id"]]) for w in items
            ),
            "forks": 4 * len(items),
            "constructed_questions": sum("question_origin" in w for w in items),
        }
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
        lookup_correct = []
        last_correct = []
        for f, r in zip(w["forks"], flat[4 * i : 4 * i + 4], strict=True):
            if f["prompt"] != r["prompt"] or f["gold"] != r["gold"][0]:
                raise ValueError("Flat query differs")
            if f["steps"] and not correct(
                str(float(execute(f["steps"])[-1])), f["gold"], True
            ):
                raise ValueError("Stored calculator action differs")
            value = public_lookup(r["prompt"])
            counts["lookup_abstained"] += value is None
            lookup_correct.append(
                value is not None and correct(value, f["gold"], not f["query"])
            )
            doc = r["prompt"].rsplit("\n\n", 1)[0]
            numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", doc)
            last_correct.append(correct(numbers[-1], f["gold"], not f["query"]))
        counts["lexical_lookup_correct"] += sum(lookup_correct)
        counts["lookup_complete"] += all(lookup_correct)
        counts["last_number_correct"] += sum(last_correct)
        counts["last_number_complete"] += all(last_correct)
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
            "source_grounded_checks": bindings,
            "original_panel_reconstructed_sha256": prior_sha,
            "public_lookup_correct": counts["lexical_lookup_correct"],
            "public_lookup_abstained": counts["lookup_abstained"],
            "public_lookup_complete_groups": counts["lookup_complete"],
            "last_number_correct": counts["last_number_correct"],
            "last_number_complete": counts["last_number_complete"],
            "fit_exposure": exposure,
        },
    )
    print(dict(counts), exposure)


def exhibits(arm, transfer=False):
    if transfer:
        from scripts import generalist_calculator_transfer as target

        pin = read(target.PIN)
        unit = "sampling_unit"
        path, requests, split, output = (
            target.TRANSFER,
            target.PUBLIC,
            target.SPLIT,
            target.SPLIT,
        )
        cohort, request_hash, expected = pin["worlds"], pin["sha256"], pin["requests"]
        if pin["design"] != digest(target.DESIGN):
            raise ValueError("Cross-publisher design changed")
    else:
        pin = read(PIN)
        if read(FOLDER / "qualification.json")["pin"] != digest(PIN):
            raise ValueError("Exhibit qualification changed")
        unit = "company"
        path, requests, split, output = (
            PANEL,
            REQUESTS,
            "calculator-exhibits",
            "exhibits",
        )
        cohort, request_hash, expected = pin["evaluation"], pin["requests"], 256
    if digest(path) != cohort or digest(requests) != request_hash:
        raise ValueError("Public or private exhibit material changed")
    worlds = read(path)["worlds"]
    batches = list(rows_for(arm, split))
    generated = [r for _, b in batches for r in b["rows"]]
    ordered = read(requests)
    if (
        len(ordered) != expected
        or len(worlds) * 4 != expected
        or [r["id"] for r in generated] != [r["id"] for r in ordered]
        or any(b["identity"]["cohort"] != request_hash for _, b in batches)
    ):
        raise ValueError("Incomplete or unmatched native exhibit runs")
    rows = []
    counts = Counter()
    complete = {}
    plain = {}
    by_wording = {}
    cpu_seconds = 0.0
    for i, w in enumerate(worlds):
        flags = []
        raw_flags = []
        for f, r in zip(w["forks"], generated[4 * i : 4 * i + 4], strict=True):
            start = time.perf_counter()
            action = deliver(r["visible"], finished=not r["capped"])
            cpu_seconds += time.perf_counter() - start
            hit = not r["capped"] and correct(
                action["answer"], f["gold"], not f["query"]
            )
            before = not r["capped"] and correct(
                r["visible"], f["gold"], not f["query"]
            )
            shape = None
            if action["status"] == "executed" and f.get("steps"):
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
                    unit: w[unit],
                    "gold": f["gold"],
                    "assistant_visible": r["visible"],
                    "delivery": action,
                    "diagnostic": shape,
                    "correct": hit,
                    "raw_scalar_correct": before,
                }
            )
        complete[w[unit]] = all(flags)
        plain[w[unit]] = all(raw_flags)
        group = w.get("question_origin", "publisher wording")
        subset = by_wording.setdefault(group, Counter())
        subset.update(
            worlds=1,
            complete=int(all(flags)),
            affected_correct=sum(flags[::2]),
            stable_correct=sum(flags[1::2]),
            affected_requests=2,
            stable_requests=2,
        )
    save(
        FOLDER / output / (arm + ".json"),
        {
            "cohort": cohort,
            "raw": {str(p): digest(p) for p, _ in batches},
            "native_service_seconds": sum(b["batch_seconds"] for _, b in batches),
            "cpu_delivery_seconds": cpu_seconds,
            "service_plus_delivery_seconds": sum(b["batch_seconds"] for _, b in batches)
            + cpu_seconds,
            "counts": counts,
            "complete": complete,
            "plain_complete": plain,
            "affected_question_origin": by_wording,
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
    from scripts.generalist_exhibit_agreement import measure
    from scripts.generalist_exhibit_plan_effects import analyze
    from scripts.generalist_exhibit_revision_errors import analyze as revision_errors
    from scripts.generalist_ordinary_agreement import run as ordinary_check
    from scripts.generalist_exhibit_switches import compare as switch_counts

    # The two controls were archived before the fitted arms generated any replies.
    # Fill the same descriptive reports for the two complete new readers.
    for reader in ACTORS[2:]:
        measure(reader, False)
        analyze(reader)
        switch_counts(reader)
        revision_errors(reader)
        ordinary_check(reader, "thinking")
    rec = {a: read(FOLDER / "exhibits" / (a + ".json")) for a in ACTORS}
    arm = ACTORS[-1]
    effects = {a: paired(rec[arm]["complete"], rec[a]["complete"]) for a in ACTORS[:-1]}
    effects["same_weights_without_execution"] = paired(
        rec[arm]["complete"], rec[arm]["plain_complete"]
    )
    retrieval = read(FOLDER / "retrieved-programs.json")
    if retrieval["public_queries"] != read(PIN)["requests"]:
        raise ValueError("Different exhibit cohort for the retrieval comparator")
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
            "paired_vs_source_open_retrieval": {
                a: paired(r["complete"], retrieval["complete"]) for a, r in rec.items()
            },
            "paired_vs_aligned_source_open": {
                a: paired(
                    r["complete"],
                    {
                        v["company"]: v["complete"]
                        for v in read(FOLDER / "heading-alignment-development.json")[
                            "reports"
                        ]["eight_aligned"]["groups"]
                    },
                )
                for a, r in rec.items()
            },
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
        "phase", choices=["qualification", "exhibits", "transfer", "ordinary", "ordinary-long", "report"]
    )
    from scripts.generalist_anchor_data import ACTORS as anchored

    from scripts.generalist_rehearsal_repeat import ARM as repeated

    from scripts.generalist_filing_fit import ARMS as filing_arms
    from scripts.generalist_filing_dose import ARM as dose
    from scripts.generalist_operand_data import ARMS as operand
    from scripts.generalist_modulation_fit import ARMS as modulated, DIAGONAL
    from scripts.generalist_service_scale_fit import ARMS as scaled
    from scripts.generalist_decision_teacher import ARMS as preserved
    from scripts.generalist_technical_rehearsal import ARMS as nonfiction
    from scripts.generalist_prose_repair import ARM as repaired
    from scripts.generalist_rehearsal_visits import ONCE

    cli.add_argument("--arm", choices=(*ACTORS, "base-q8", *anchored, repeated, *ONCE, *filing_arms, dose, repaired, *nonfiction.values(), *preserved, *operand, *scaled, *modulated, *DIAGONAL))
    a = cli.parse_args()
    if a.phase == "qualification":
        audit()
    elif a.phase == "report":
        report()
    elif a.arm is None:
        cli.error("Reader required for this phase")
    elif a.phase in ("ordinary", "ordinary-long"):
        ordinary(a.arm, "thinking-long" if a.phase == "ordinary-long" else "thinking")
    else:
        exhibits(a.arm, transfer=a.phase == "transfer")
