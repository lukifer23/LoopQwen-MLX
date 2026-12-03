"""Enroll verified calculations, amended financial exhibits and ordinary language rehearsal."""

import argparse
import json
import math
import random
import re
import sqlite3
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction

from mlx_lm.tokenizer_utils import load

from loopqwen.calculator_tool import execute
from loopqwen.generalist_calculator import decimal_answer
from loopqwen.generate_cli import render
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_material import DATA, EXT, OUT, ROOT, fingerprint, lines
from scripts.generalist_panel import grams
from scripts.generalist_seed_proposals import historical_prompts
from scripts.report_calculation_material import OPERATORS, finance, gsm, scalar

DESIGN = ROOT / "calculator-learning.md"
TRAIN = DATA / "calculator-learning.jsonl"
PANEL = DATA / "calculator-exhibit-worlds.json"
REQUESTS = DATA / "calculator-exhibits.json"
PIN = ROOT / "calculator-learning.json"
QUESTION_REVIEW = ROOT / "calculator-question-review.json"
TOKENS = re.compile(r"(\w+)\(([^(),]+), ([^(),]+)\)")


def printed(value):
    return format(value, "f") if isinstance(value, Decimal) else str(value)


def amended_cell(text, original, updated):
    match = re.search(r"\d[\d,]*(?:\.\d+)?", text)
    if match is None or original * updated < 0:
        raise ValueError("cannot preserve cell notation")
    style = ",f" if "," in match[0] else "f"
    number = format(abs(updated), style)
    if original == 0 and updated < 0:
        number = "-" + number
    rendered = text[: match.start()] + number + text[match.end() :]
    if scalar(rendered) != updated:
        raise ValueError("changed numeric rendering")
    return rendered


def exhibit(source, db):
    qa = source["qa"]
    if not qa["gold_inds"] or any(not k.startswith("table_") for k in qa["gold_inds"]):
        raise ValueError("requires non-table evidence")
    checked = finance(source)
    table = source["table"]
    if any(len(row) != len(table[0]) for row in table):
        raise ValueError("ragged table")
    cells = defaultdict(list)
    for i, row in enumerate(table[1:], 1):
        for j, text in enumerate(row[1:], 1):
            if not row[0].strip() or not table[0][j].strip() or "%" in text:
                continue
            try:
                value = scalar(text)
            except ValueError:
                continue
            cells[value].append((i, j))
    program = TOKENS.findall(qa["program"])
    inputs = {}
    for _, left, right in program:
        for operand in (left, right):
            if operand.startswith(("#", "const_")):
                continue
            value = scalar(operand)
            if "%" in operand or len(cells[value]) != 1:
                raise ValueError("unresolved numeric cell")
            inputs[operand] = cells[value][0]
    if not inputs:
        raise ValueError("no editable operand")
    rng = random.Random("calculator-edition/" + source["id"])
    edited = rng.choice(sorted(set(inputs.values())))
    stable = [
        (v, pos[0])
        for v, pos in cells.items()
        if len(pos) == 1
        and pos[0] != edited
        and sum(r[0].strip() == table[pos[0][0]][0].strip() for r in table) == 1
        and table[0].count(table[0][pos[0][1]]) == 1
    ]
    if not stable:
        raise ValueError("ambiguous follow-up")
    fixed_value, (row, col) = rng.choice(sorted(stable))
    old_value = scalar(table[edited[0]][edited[1]])
    places = Decimal(1).scaleb(min(0, old_value.as_tuple().exponent))
    change = max(
        places, (abs(old_value) * Decimal("0.13")).quantize(places)
    ) * rng.choice((-1, 1))
    versions, plans, goals = [], [], []
    for edition in (0, 1):
        edited_table = [list(r) for r in table]
        if edition:
            edited_table[edited[0]][edited[1]] = amended_cell(
                table[edited[0]][edited[1]], old_value, old_value + change
            )
        steps, numbers = [], []
        for op, left, right in program:
            args = []
            values = []
            for arg in (left, right):
                if arg.startswith("#"):
                    k = int(arg[1:])
                    args.append("r" + str(k + 1))
                    values.append(numbers[k])
                else:
                    if arg.startswith("const_"):
                        v = scalar(arg.removeprefix("const_").replace("m", "-"))
                    else:
                        i, j = inputs[arg]
                        v = scalar(edited_table[i][j])
                    args.append(printed(v))
                    values.append(float(v))
            symbol = OPERATORS[op]
            steps.append(f"({args[0]}) {symbol} ({args[1]})")
            numbers.append(db.execute(f"SELECT ? {symbol} ?", values).fetchone()[0])
            if numbers[-1] is None:
                raise ValueError("undefined amended operation")
        if len(checked["steps"]) == len(program) + 1:
            steps.append(f"r{len(program)} * 100")
            numbers[-1] *= 100
        actual = execute(steps)[-1]
        if not math.isclose(float(actual), numbers[-1], rel_tol=1e-10, abs_tol=1e-8):
            raise ValueError("independent arithmetic disagreement")
        if (
            edition == 0
            and abs(float(actual) - float(checked["gold"]))
            > float(checked["tolerance"]) + 1e-9
        ):
            raise ValueError("source answer disagreement")
        versions.append("\n".join(" | ".join(r) for r in edited_table))
        plans.append(steps)
        goals.append(decimal_answer(actual))
    if goals[0] == goals[1] or abs(float(goals[0]) - float(goals[1])) <= 1e-5 * max(
        1, abs(float(goals[0]))
    ):
        raise ValueError("ineffective edit")
    affected = qa["question"] + (
        " Give the numerical answer in percentage points."
        if "%" in str(qa["answer"])
        else " Give the numerical answer in the units requested."
    )
    affected += " Give at least four decimal places for a non-integer result."
    followup = f'What number appears in row "{table[row][0]}" under "{table[0][col]}"?'
    world = {
        "id": source["id"],
        "report": "/".join(source["filename"].split("/")[:2]),
        "company": source["filename"].split("/")[0],
        "expert_program": qa["program"],
        "publisher_answer": str(qa["answer"]),
        "edit": {
            "cell": list(edited),
            "before": printed(old_value),
            "after": printed(old_value + change),
        },
        "forks": [],
    }
    for edition in (0, 1):
        doc = "Use this what-if exhibit as printed.\n" + versions[edition]
        for q, question in enumerate((affected, followup)):
            world["forks"].append(
                {
                    "edition": edition,
                    "query": q,
                    "prompt": doc + "\n\n" + question,
                    "gold": goals[edition] if q == 0 else printed(fixed_value),
                    "steps": plans[edition] if q == 0 else None,
                }
            )
    return world


def school(row):
    checked = gsm(row)
    question = row["question"]
    numbers = {
        Fraction(x.replace(",", ""))
        for x in re.findall(r"\d[\d,]*(?:\.\d+)?", question)
    }
    prior = []
    steps = []
    for expr in checked["steps"]:
        # Replace an annotated intermediate only when it is unambiguous and not
        # an explicit source quantity. All original annotated equalities were executed.
        def operand(m):
            value = Fraction(m[0])
            if value not in numbers and prior.count(value) == 1:
                return "r" + str(prior.index(value) + 1)
            return m[0]

        transformed = re.sub(r"\d+(?:\.\d+)?", operand, expr)
        steps.append(transformed)
        value = execute(steps)[-1]
        if value != execute([expr])[0]:
            raise ValueError("rewritten expression changed")
        prior.append(value)
    if prior[-1] != Fraction(checked["gold"]):
        raise ValueError("school program differs")
    return {
        "id": checked["id"],
        "prompt": question,
        "steps": steps,
        "gold": decimal_answer(prior[-1]),
    }


def build():
    tok = load(local_snapshot())
    held = set()
    ids = set()
    hashes = set()
    inputs = {}
    for split in (
        "development",
        "confirmation",
        "transfer",
        "field",
        "finance-interventions",
        "training-errors",
        "seed-proposals",
    ):
        path = DATA / (split + ".json")
        inputs[str(path)] = digest(path)
        for r in read(path):
            ids.update([str(r["group"]), str(r.get("key", "")), str(r["id"])])
            hashes.add(fingerprint(r["prompt"]))
            held.update(grams(r["prompt_ids"], 8))
    historical = historical_prompts(tok, inputs, held, ids, hashes)

    def eligible(text):
        return fingerprint(text) not in hashes and not (
            grams(tok.encode(text), 1) & held
        )

    sources = {}
    gsm_path = EXT / "gsm-train.jsonl"
    fin_path = EXT / "finqa/train.json"
    traj = DATA / "trajectory.jsonl"
    for path in (gsm_path, fin_path, traj):
        sources[str(path)] = digest(path)
    if sources[str(traj)] != read(ROOT / "trajectory-data.json")["sha256"]:
        raise ValueError("Changed ordinary training stream")
    worlds = []
    seen_pages = set()
    seen_reports = set()
    failures = Counter()
    with sqlite3.connect(":memory:") as db:
        for r in sorted(
            read(fin_path), key=lambda x: fingerprint("exhibit-42019/" + x["id"])
        ):
            report = "/".join(r["filename"].split("/")[:2])
            if (
                r["filename"] in seen_pages
                or report in seen_reports
                or {r["id"], r["filename"], report} & ids
            ):
                continue
            try:
                w = exhibit(r, db)
            except (
                ValueError,
                TypeError,
                KeyError,
                ZeroDivisionError,
                SyntaxError,
                IndexError,
                ArithmeticError,
            ) as exc:
                failures[str(exc)[:90]] += 1
                continue
            if any(
                len(tok.encode(x["prompt"])) > 1200 or not eligible(x["prompt"])
                for x in w["forks"]
            ):
                continue
            worlds.append(w)
            seen_pages.add(r["filename"])
            seen_reports.add(report)
    rng = random.Random(42019)
    rng.shuffle(worlds)
    # One report per evaluation company. Exclude those companies entirely from fitting.
    panel = []
    companies = set()
    for w in worlds:
        if w["company"] not in companies:
            panel.append(w)
            companies.add(w["company"])
        if len(panel) == 64:
            break
    reviewed = read(QUESTION_REVIEW)
    sources[str(QUESTION_REVIEW)] = digest(QUESTION_REVIEW)
    excluded = {k for k, v in reviewed.items() if v["question"] is None}
    training = [
        w for w in worlds if w["company"] not in companies and w["id"] not in excluded
    ][:128]
    applied = set()
    for w in panel + training:
        entry = reviewed.get(w["id"])
        if entry is None:
            continue
        if w["id"] in excluded:
            raise ValueError("Ineligible source in final panel")
        for f in w["forks"]:
            if f["query"] == 0:
                doc, original = f["prompt"].rsplit("\n\n", 1)
                suffix = original.removeprefix(entry["source_question"])
                if suffix == original or not suffix.startswith(
                    " Give the numerical answer"
                ):
                    raise ValueError(
                        f"Review and original question differ for {w['id']}"
                    )
                f["prompt"] = doc + "\n\n" + entry["question"] + suffix
                if not eligible(f["prompt"]) or len(tok.encode(f["prompt"])) > 1200:
                    raise ValueError(
                        "Reviewed question overlaps a protected prompt or exceeds the budget"
                    )
        w["question_origin"] = "constructed after operand and wording review"
        applied.add(w["id"])
    if applied | excluded != reviewed.keys():
        raise ValueError("A reviewed example moved outside the registered cohorts")
    if len(training) != 128 or len(panel) != 64:
        raise ValueError(
            (
                "independent exhibits",
                len(worlds),
                len(training),
                len(panel),
                failures.most_common(5),
            )
        )
    prior = {
        r["source_id"]
        for path in (DATA / "distill.jsonl", DATA / "training.jsonl", traj)
        for r in lines(path)
    }
    schools = []
    seen_school = set()
    for r in sorted(
        lines(gsm_path), key=lambda x: fingerprint("program-42019/" + x["question"])
    ):
        if (
            fingerprint(r["question"]) in prior
            or fingerprint(r["question"]) in seen_school
            or not eligible(r["question"])
        ):
            continue
        try:
            item = school(r)
        except (ValueError, TypeError, SyntaxError, ArithmeticError):
            continue
        if item["id"] in ids or len(tok.encode(item["prompt"])) > 1000:
            continue
        seen_school.add(fingerprint(r["question"]))
        schools.append(item)
        if len(schools) == 512:
            break
    if len(schools) != 512:
        raise ValueError(len(schools))
    numeric = []
    for w in training:
        for item in w["forks"]:
            numeric.append(
                {
                    **item,
                    "id": w["id"],
                    "family": "edited-report" if item["query"] == 0 else "stable-cell",
                }
            )
    numeric.extend({**r, "family": "school-program"} for r in schools)
    for r in numeric:
        p = tok.encode(render(tok, r.pop("prompt"), True)[0])
        work = "\n".join(f"r{i} = {s}" for i, s in enumerate(r["steps"] or [], 1))
        prefix = work + ("\n" if work else "") + "</think>\n\n"
        visible = r["gold"]
        action = (
            json.dumps(
                {"name": "calculate", "arguments": {"steps": r["steps"]}},
                separators=(",", ":"),
            )
            if r["steps"]
            else visible
        )
        r.update(
            p=p,
            scalar=tok.encode(prefix + visible + "<|im_end|>"),
            program=tok.encode(prefix + action + "<|im_end|>"),
        )
        if max(len(r["scalar"]), len(r["program"])) + len(p) > 1536:
            raise ValueError("excessive sequence")
    pools = defaultdict(list)
    for r in lines(traj):
        pools[r["family"]].append(r)
    if len(pools) != 8:
        raise ValueError(pools.keys())
    natural = []
    for family, pool in sorted(pools.items()):
        for r in sorted(
            pool, key=lambda v: fingerprint("rehearsal-42019/" + v["prompt_hash"])
        )[:128]:
            natural.append(
                {
                    "family": family,
                    "id": r["source_id"],
                    "p": r["p"],
                    "answer": r["a"],
                    "boundary": r["boundary"],
                }
            )
    if len(numeric) != len(natural) or len(numeric) != 1024:
        raise ValueError("cohort size")
    rng.shuffle(numeric)
    rng.shuffle(natural)
    stream = [r for pair in zip(numeric, natural, strict=True) for r in pair]
    tmp = TRAIN.with_suffix(".tmp")
    with tmp.open("w") as f:
        for r in stream:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    tmp.replace(TRAIN)
    save(PANEL, {"worlds": panel})
    requests = []
    for w in panel:
        for r in w["forks"]:
            requests.append(
                {
                    "id": f"{w['id']}/{r['edition']}/{r['query']}",
                    "group": w["company"],
                    "family": "edited-calculation"
                    if r["query"] == 0
                    else "stable-lookup",
                    "prompt": r["prompt"],
                    "prompt_ids": tok.encode(render(tok, r["prompt"], True)[0]),
                    "gold": [r["gold"]],
                    "grader": "number",
                    "cap": 192,
                }
            )
    save(REQUESTS, requests)
    save(
        ROOT / "calculator-exhibits.json",
        {
            "sha256": digest(REQUESTS),
            "worlds": digest(PANEL),
            "design": digest(DESIGN),
            "requests": len(requests),
        },
    )

    ledger = OUT / "calculator-learning"
    save(ledger / "training-exhibits.json", {"worlds": training})
    save(
        PIN,
        {
            "design": digest(DESIGN),
            "training": digest(TRAIN),
            "evaluation": digest(PANEL),
            "requests": digest(REQUESTS),
            "training_worlds": digest(ledger / "training-exhibits.json"),
            "sources": sources,
            "protected": inputs,
            "historical_panels": historical,
            "counts": Counter(r["family"] for r in stream),
            "distinct_training_reports": len(training),
            "distinct_evaluation_companies": len(companies),
            "training_companies": sorted({r["company"] for r in training}),
            "evaluation_companies": sorted(companies),
            "eligible_report_pages": len(worlds),
            "reviewed_rewrites": sorted(applied),
            "excluded_source_questions": sorted(excluded),
            "school_source_hashes_in_prior_fit_pools": sum(
                fingerprint(r["prompt"]) in prior for r in schools
            ),
            "input_tokens": sum(len(r["p"]) for r in stream),
            "target_tokens": {
                m: sum(len(r["answer"] if "answer" in r else r[m]) for r in stream)
                for m in ("scalar", "program")
            },
            "rejections": failures,
        },
    )
    print("enrolled", len(stream), len(panel), digest(TRAIN), digest(PANEL), flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    build()
