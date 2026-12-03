"""Measure checked generated arithmetic without passing labels to the deployed rule."""

import argparse
import time
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np

from loopqwen.checked_equation import check
from loopqwen.io import digest, read, save
from scripts.generalist_content import content
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_mine import judgment
from scripts.generalist_report_fallback import agrees
from scripts.generalist_score import grade, instruction_flags, numeric

PARENT = "distilled-12031-4096-q8"
STUDENTS = [f"preference-{seed}-2048-q8" for seed in (12031, 28019)]
TRAJECTORY = [
    f"trajectory-{mode}-12031-{horizon}-q8"
    for mode in ("full", "answer")
    for horizon in (512, 2048)
]


def panel(arm, split, protocol):
    public = DATA / (split + ".json")
    inputs = {str(public): digest(public)}
    pin = (
        read(ROOT / "training-errors.json")
        if split == "training-errors"
        else read(ROOT / "panels.json")["splits"][split]
    )
    if inputs[str(public)] != pin["sha256"]:
        raise ValueError("Foreign cohort")
    items = read(public)
    files = sorted(
        (OUT / "generation" / split / protocol / "batch-8" / arm).glob("*.json")
    )
    decisions = []
    for p in files:
        b = read(p)
        inputs[str(p)] = digest(p)
        if (
            b["identity"]["cohort"] != pin["sha256"]
            or b["identity"]["protocol"] != protocol
        ):
            raise ValueError(p)
        for r in b["rows"]:
            item = items[len(decisions)]
            if r["id"] != item["id"]:
                raise ValueError(r["id"])
            t = time.perf_counter_ns()
            answer, trace = check(r["text"], not r["capped"])
            ns = time.perf_counter_ns() - t
            if trace is None and answer != r["visible"]:
                raise ValueError("Checker altered an unhandled reply")
            decisions.append((r, answer, trace, ns))
    if len(decisions) != len(items) or len({r["id"] for r, *_ in decisions}) != len(
        items
    ):
        raise ValueError("Incomplete native outputs")
    changes = []
    counts = Counter()
    by_family = defaultdict(Counter)
    training = split == "training-errors"
    finance = {}
    financial_counts = Counter()
    if not training:
        source = ROOT / "finance-interventions.json"
        inputs[str(source)] = digest(source)
        finance = {s["id"]: s for s in read(source)["sources"] if "calculated" in s}
        p = OUT / "scores" / split / protocol / "batch-8" / (arm + ".json")
        q = OUT / "content" / split / protocol / (arm + ".json")
        inputs.update({str(p): digest(p), str(q): digest(q)})
        scores = {r["id"]: r for r in read(p)["rows"]}
        screens = {r["id"]: r["screen"] for r in read(q)["rows"]}
    for item, (r, ans, trace, ns) in zip(items, decisions, strict=True):
        if training:
            old = (
                judgment(r["family"], r["visible"], item["gold"])
                if not r["capped"]
                else None
            )
            new = judgment(r["family"], ans, item["gold"]) if trace else old
            a, b = old, new
        else:
            base = scores[r["id"]]
            old = base["primary"]
            a = screens.get(r["id"], base.get("strict_checker", False))
            if not trace:
                new, b = old, a
            elif item["grader"] == "ifeval":
                new = b = instruction_flags([{"gold": item["gold"], "answer": ans}])[0]
            else:
                new = grade(item, ans)
                b = content(item, ans)
        if item["id"] in finance:
            spec = finance[item["id"]]
            exact = float(Fraction(spec["calculated"]))
            shown = numeric(str(spec["human_target"]))
            tol = float(spec["tolerance"])
            financial_counts["n"] += 1
            for label, text in (("before", r["visible"]), ("after", ans)):
                if not r["capped"]:
                    financial_counts["displayed_precision_" + label] += agrees(
                        text, shown, tol
                    )
                    financial_counts["unrounded_" + label] += agrees(text, exact, 1e-6)
        step = Counter(
            n=1,
            checked=trace is not None,
            nanoseconds=ns,
            before=old is True,
            after=new is True,
            rescues=(new is True and old is False),
            spoils=(old is True and new is False),
            keeps=old is True and new is True,
            unchanged_errors=old is False and new is False,
            unverified=old is None or new is None,
            screened_before=a is True,
            screened_after=b is True,
        )
        counts.update(step)
        by_family[item["family"]].update(step)
        if trace:
            changes.append(
                {
                    "id": r["id"],
                    "family": r["family"],
                    "new_answer": ans,
                    "before": old,
                    "after": new,
                    "trace": trace,
                }
            )
    report = {
        "inputs": inputs,
        "design": digest(ROOT / "checked-equations.md"),
        "cohort": split,
        "arm": arm,
        "protocol": protocol,
        "totals": counts,
        "by_family": dict(by_family),
        "changed": changes,
    }
    if not training:
        report["completed_executable_finance_sensitivity"] = financial_counts
        rng = np.random.default_rng(60279)
        draws = []
        for _, cs in sorted(by_family.items()):
            delta = (
                [1] * cs["rescues"]
                + [-1] * cs["spoils"]
                + [0] * (cs["n"] - cs["rescues"] - cs["spoils"])
            )
            draws.append(rng.choice(delta, (12000, len(delta))).mean(axis=1))
        report["paired_interval"] = np.quantile(
            np.mean(draws, axis=0), [0.025, 0.975]
        ).tolist()
    save(OUT / "checked-equations" / split / protocol / (arm + ".json"), report)
    print(arm, split, protocol, dict(counts))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    grounded = [
        f"grounded-{seed}-{horizon}-q8"
        for seed in (12031, 28019)
        for horizon in (512, 2048)
    ]
    cli.add_argument("arm", choices=["base", PARENT, *STUDENTS, *TRAJECTORY, *grounded])
    cli.add_argument("split", choices=["development", "training-errors"])
    cli.add_argument("protocol", choices=["thinking", "thinking-long"])
    panel(**vars(cli.parse_args()))
