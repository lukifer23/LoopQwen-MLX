"""Reverse the financial evidence presentation while keeping each question and budget fixed."""

import argparse
import time
from collections import Counter
from pathlib import Path

from mlx_lm.tokenizer_utils import load

from loopqwen.generalist_calculator import deliver
from loopqwen.generalist_cli import prompt_ids
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_anchor_data import ACTORS as CONTINUATIONS
from scripts.generalist_calculator_data import PANEL, REQUESTS
from scripts.generalist_calculator_results import FOLDER as EXHIBITS
from scripts.generalist_calculator_results import correct, paired, rows_for
from scripts.generalist_campaign import commands
from scripts.generalist_material import DATA, EXT, OUT, ROOT
from scripts.generalist_score import grade

SPLIT = "report-context"
DESIGN = ROOT / (SPLIT + ".md")
PIN = DESIGN.with_suffix(".json")
PUBLIC = DATA / (SPLIT + ".json")
FOLDER = OUT / "ordinary-anchor" / SPLIT
ARMS = ("base", CONTINUATIONS[0])
LIMIT = ("generalist-report-context", 600)
HEADING = "Use this what-if exhibit as printed.\n"


def build():
    dev = DATA / "development.json"
    if digest(dev) != read(ROOT / "panels.json")["splits"]["development"]["sha256"]:
        raise ValueError("Changed ordinary cohort")
    originals = [r for r in read(dev) if r["family"] == "financial-reports"]
    compact = read(REQUESTS)
    ref = read(ROOT / "calculator-learning.json")
    if digest(PANEL) != ref["evaluation"] or digest(REQUESTS) != ref["requests"]:
        raise ValueError("Changed executable worlds")
    keys = {r["key"] for r in originals} | {r["id"].rsplit("/", 2)[0] for r in compact}
    sources = {}
    source_hashes = {}
    for part in ("train", "dev", "test"):
        p = EXT / "finqa" / (part + ".json")
        source_hashes[part] = digest(p)
        for item in read(p):
            if item["id"] in keys:
                if item["id"] in sources:
                    raise ValueError("Ambiguous publisher source")
                sources[item["id"]] = item
    tok = load(local_snapshot())
    rows = []

    def add(row, prompt, family):
        rows.append(
            {
                "id": row["id"],
                "group": row["group"],
                "family": family,
                "prompt": prompt,
                "prompt_ids": prompt_ids(tok, prompt, False),
                "cap": row["cap"],
            }
        )

    for rr in originals:
        source = sources[rr["key"]]
        question = source["qa"]["question"]
        table = "\n".join(" | ".join(row) for row in source["table"])
        if table not in rr["prompt"] or not rr["prompt"].endswith(question):
            raise ValueError("Public table or question differs from original request")
        add(rr, HEADING + table + "\n\n" + question, "ordinary-table")
    for rr in compact:
        source = sources[rr["id"].rsplit("/", 2)[0]]
        prose = "\n".join(source["pre_text"] + source["post_text"]).strip()
        if not prose or not rr["prompt"].startswith(HEADING):
            raise ValueError("Missing original filing or governing exhibit")
        add(
            rr,
            "Context from the original filing. The displayed exhibit governs this question.\n"
            + prose
            + "\n\n"
            + rr["prompt"],
            "expanded-" + rr["family"],
        )
    if (
        len(originals) != 32
        or len(compact) != 256
        or len({r["id"] for r in rows}) != 288
    ):
        raise ValueError("Different financial selection")
    save(PUBLIC, rows)
    save(
        PIN,
        {
            "design": digest(DESIGN),
            "sha256": digest(PUBLIC),
            "original": digest(dev),
            "compact": digest(REQUESTS),
            "worlds": digest(PANEL),
            "publishers": source_hashes,
            "lengths": {
                f: [min(s), max(s), sum(s)]
                for f in sorted({r["family"] for r in rows})
                if (s := [len(r["prompt_ids"]) for r in rows if r["family"] == f])
            },
        },
    )


def analyze(arm, *, observed=False):
    pin = read(PIN)
    source = read(PUBLIC)
    batches = list(rows_for(arm, SPLIT))
    generated = [r for _, b in batches for r in b["rows"]]
    planned = len(source)
    if observed:
        source = source[:len(generated)]
    if (
        pin["sha256"] != digest(PUBLIC)
        or any(b["identity"]["cohort"] != pin["sha256"] for _, b in batches)
        or [r["id"] for r in generated] != [r["id"] for r in source]
    ):
        raise ValueError("Incomplete or unmatched report-context generations")
    ordinary = {
        r["id"]: r
        for r in read(DATA / "development.json")
        if r["family"] == "financial-reports"
    }
    checked = {
        r["id"]
        for r in read(ROOT / "finance-interventions.json")["sources"]
        if "calculated" in r
    }
    if len(checked) != 28:
        raise ValueError("Independent reference changed")
    scores = read(
        OUT / "scores/development/thinking-calculator/batch-8" / (arm + ".json")
    )
    original = {r["id"]: r["primary"] for r in scores["rows"] if r["id"] in ordinary}
    prior = read(EXHIBITS / "exhibits" / (arm + ".json"))
    prior_answers = {r["id"]: r["correct"] for r in prior["rows"]}
    exact = {r["id"]: r for r in read(REQUESTS)}
    replies, tables, groups, cost = [], {}, {}, Counter()
    for r, public in zip(generated, source, strict=True):
        start = time.perf_counter()
        action = deliver(r["visible"], finished=not r["capped"])
        cost["cpu_delivery_seconds"] += time.perf_counter() - start
        key = r["id"]
        if key in ordinary:
            hit = not r["capped"] and grade(ordinary[key], action["answer"])
            tables[key] = hit
            before = original[key]
        else:
            gold = exact[key]
            hit = not r["capped"] and correct(
                action["answer"], gold["gold"][0], key.endswith("/0")
            )
            groups.setdefault(r["group"], []).append(hit)
            before = prior_answers[key]
        replies.append(
            {
                "id": key,
                "group": r["group"],
                "family": public["family"],
                "before": before,
                "correct": hit,
                "action": action,
                "capped": r["capped"],
            }
        )
    if observed and len(generated) < planned:
        complete = {k: all(v) for k, v in groups.items() if len(v) == 4}
        save(FOLDER / (arm + "-partial.json"), {
            "enrollment": digest(PIN),
            "raw": {str(p): digest(p) for p, _ in batches},
            "observed": len(replies), "planned": planned, "answers": replies,
            "complete_groups": complete,
            "compact_correct_on_same_groups": {k: prior["complete"][k] for k in complete},
            "partial_groups": {k: len(v) for k,v in groups.items() if len(v) < 4},
            "scope": "Ordered prefix completed before budget stop. Complete groups require all four forks. No extrapolation to missing sources.",
        })
        return
    if len(groups) != 64 or any(len(flags) != 4 for flags in groups.values()):
        raise ValueError("Incomplete company group")
    complete = {key: all(flags) for key, flags in groups.items()}
    effect = paired(complete, prior["complete"])
    conditions = {}
    for name in sorted({row["family"] for row in replies}):
        selected = [r for r in replies if r["family"] == name]
        conditions[name] = {
            "n": len(selected),
            "correct": sum(r["correct"] for r in selected),
            "previous": sum(r["before"] for r in selected),
            "capped": sum(r["capped"] for r in selected),
        }
    cost["batch_seconds"] = sum(b["batch_seconds"] for _, b in batches)
    cost["prompt_tokens"] = sum(r["prompt_tokens"] for r in generated)
    cost["generated_tokens"] = sum(len(r["ids"]) for r in generated)
    save(
        FOLDER / (arm + ".json"),
        {
            "enrollment": digest(PIN),
            "raw": {str(p): digest(p) for p, _ in batches},
            "conditions": conditions,
            "cost": cost,
            "answers": replies,
            "complete": complete,
            "effect": effect,
            "material_distraction": effect["gain"] <= -0.05
            and effect["interval"][1] < 0,
            "table_vs_original": paired(tables, original),
            "audited_table_vs_original": paired(
                {k: tables[k] for k in checked}, {k: original[k] for k in checked}
            ),
        },
    )
    print(
        arm, sum(tables.values()), "of 32", sum(complete.values()), "of 64", flush=True
    )


if __name__ == "__main__":
    from scripts.generalist_filing_fit import ARMS as FILING_ARMS
    from scripts.generalist_prose_repair import ARM as REPAIRED
    from scripts.generalist_operand_data import ARMS as operand
    from scripts.generalist_decision_teacher import ARMS as preserved
    from scripts.generalist_technical_rehearsal import ARMS as TECHNICAL_ARMS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("build", "run", *ARMS, *FILING_ARMS, REPAIRED, *TECHNICAL_ARMS.values(), *preserved, *operand))
    parser.add_argument("--observed", action="store_true", help="Grade only the saved prefix after an interrupted evaluation.")
    args = parser.parse_args()
    phase = args.phase
    if phase == "build":
        build()
    elif phase == "run":
        run, _ = commands(
            Path("outputs/generalist-report-context"), FOLDER / "commands.json"
        )
        for arm in ARMS:
            run("evaluate", arm, SPLIT)
            run("report_context", arm)
    else:
        analyze(phase, observed=args.observed)
