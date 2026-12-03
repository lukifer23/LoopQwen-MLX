"""Evaluate held-out preference margin against the frozen parent, independently of free generation."""

import argparse
import time

import numpy as np

from loopqwen.generalist import load_native
from loopqwen.io import digest, read, save
from scripts.generalist_fit import BUDGET, RELEASE
from scripts.generalist_material import DATA, OUT, ROOT, lines
from scripts.generalist_preference_fit import sequence, summed_nll
from scripts.middle_depth_budget import worker


def evaluate(arm, parent):
    path = DATA / "preferences-validation.jsonl"
    pin = read(ROOT / "preference-data.json")["splits"]["validation"]
    if digest(path) != pin["sha256"]:
        raise ValueError(path)
    rows = list(lines(path))
    dest = OUT / "preference-validation" / (arm + ".json")
    target = RELEASE / (arm + ".safetensors")
    if dest.exists():
        v = read(dest)
        if v["model"] != digest(target) or v["cohort"] != pin["sha256"]:
            raise ValueError(dest)
        return
    baseline = None
    if parent:
        ref = read(OUT / "preference-validation" / (parent + ".json"))
        if ref["cohort"] != pin["sha256"] or ref["model"] != digest(
            RELEASE / (parent + ".safetensors")
        ):
            raise ValueError(parent)
        baseline = {r["id"]: r for r in ref["rows"]}
    with worker(
        "eval", "preference-validation-" + arm, root=OUT, budgets=BUDGET
    ) as guard:
        model, _ = load_native(candidate=True, weights=target)
        measured = []
        for r in rows:
            start = time.monotonic()
            nll = [
                float(summed_nll(model, *sequence(r["p"], r[s])))
                for s in ("chosen", "rejected")
            ]
            lens = [len(r["chosen"]), len(r["rejected"])]
            delta = nll[1] - nll[0]
            rr = {
                "id": r["id"],
                "source": r["source"],
                "tokens": lens,
                "nll": nll,
                "log_odds": delta,
                "preferred_by_mean_logprob": nll[0] / lens[0] < nll[1] / lens[1],
                "seconds": time.monotonic() - start,
            }
            if baseline is not None:
                rr["relative_log_odds"] = delta - baseline[r["id"]]["log_odds"]
            measured.append(rr)
            guard()
        summary = {
            "n": len(measured),
            "normalized_correct": sum(r["preferred_by_mean_logprob"] for r in measured),
            "summed_correct": sum(r["log_odds"] > 0 for r in measured),
        }
        if baseline is not None:
            d = np.array([r["relative_log_odds"] for r in measured])
            summary.update(
                positive_relative_margin=int(sum(d > 0)),
                median_relative_margin=float(np.median(d)),
            )
        save(
            dest,
            {
                "model": digest(target),
                "parent": parent,
                "cohort": pin["sha256"],
                "summary": summary,
                "rows": measured,
            },
        )
        print(arm, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("--parent")
    evaluate(**vars(p.parse_args()))
