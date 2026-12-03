"""Retain literal grading while exposing supported prose and producing blinded audit packets."""

import argparse
import re
from collections import Counter, defaultdict
from scripts.generalist_material import DATA, OUT, fingerprint
from scripts.generalist_score import grade, norm
from loopqwen.io import read, save


def contains(ref, answer):
    return bool(norm(ref)) and " " + norm(ref) + " " in " " + norm(answer) + " "


def content(r, text):
    if not text:
        return False
    if r["grader"] == "span":
        return any(contains(a, text) for a in r["gold"])
    if r["grader"] == "choice":
        if grade(r, text):
            return True
        letter, opt = r["gold"]
        cleaned = text.replace("*", "").strip()
        pick = re.search(
            r"(?:the (?:best |correct )?(?:option|answer|choice) (?:is|would be)|(?:final )?answer\s*:)\s*\(?([A-H])(?:[\s.):]|$)",
            cleaned,
            re.I,
        )
        if pick:
            return pick[1].upper() == letter
        return contains(opt, cleaned)
    return grade(r, text)


def audit(arm, split, protocol):
    g = {r["id"]: r for r in read(DATA / (split + ".json"))}
    folder = OUT / "generation" / split / protocol / "batch-8" / arm
    exact = read(OUT / "scores" / split / protocol / "batch-8" / (arm + ".json"))
    grades = {r["id"]: r for r in exact["rows"]}
    questions = []
    stats = defaultdict(Counter)
    for path in sorted(folder.glob("*.json")):
        for r in read(path)["rows"]:
            x = g[r["id"]]
            s = stats[r["family"]]
            s["n"] += 1
            s["strict"] += grades[r["id"]]["primary"]
            v = r["visible"]
            c = (
                grades[r["id"]].get("strict_checker", False)
                if x["grader"] == "ifeval"
                else content(x, v)
            )
            s["visible_content_screen"] += c
            if x["grader"] in ("span", "choice", "number", "label"):
                # Fixed independently salted order, same references and source for every arm.
                token = fingerprint(
                    "g-review-8173/" + arm + "/" + r["id"] + "/" + protocol
                )[:18]
                questions.append(
                    dict(
                        key=token,
                        id=r["id"],
                        family=r["family"],
                        reference=x["gold"],
                        question=x["prompt"],
                        visible=v,
                        capped=r["capped"],
                        strict=grades[r["id"]]["primary"],
                        screen=c,
                    )
                )
    save(
        OUT / "content" / split / protocol / (arm + ".json"),
        dict(
            by_family=stats,
            rows=[
                {k: r[k] for k in ("key", "id", "strict", "screen")} for r in questions
            ],
        ),
    )
    save(DATA / "content" / split / protocol / (arm + ".json"), questions)
    print(arm, {k: dict(c) for k, c in stats.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("split")
    p.add_argument("--protocol", default="thinking")
    a = p.parse_args()
    audit(a.arm, a.split, a.protocol)
