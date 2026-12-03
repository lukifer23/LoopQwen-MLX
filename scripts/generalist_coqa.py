"""Run the publisher's exact and token-F1 metrics on the enrolled first-turn subset."""

import argparse
import runpy
from statistics import mean

from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, EXT, OUT, ROOT
from scripts.generalist_sources import fetch

SCORER = {
    "source": "https://downloads.cs.stanford.edu/nlp/data/coqa/evaluate-v1.0.py",
    "sha256": "d42f70d686abc724a9169947a487f4509087ee69804277cc73950682cb700b4d",
    "bytes": 10564,
}


def score(arm, protocol, split):
    code = DATA / "coqa-evaluate-v1.0.py"
    if not code.exists():
        fetch(code, SCORER)
    if digest(code) != SCORER["sha256"]:
        raise ValueError(code)
    document = EXT / "coqa/coqa-dev-v1.0.json"
    pin = read(ROOT / "panels.json")
    if digest(document) != pin["source_sha256"][str(document)]:
        raise ValueError(document)
    judge = runpy.run_path(str(code))["CoQAEvaluator"](str(document))
    cohort = read(DATA / (split + ".json"))
    keys = {r["id"]: r["key"] for r in cohort if r["family"] == "story-comprehension"}
    results = []
    for f in sorted(
        (OUT / "generation" / split / protocol / "batch-8" / arm).glob("*.json")
    ):
        for r in read(f)["rows"]:
            if r["id"] in keys:
                details = judge.compute_turn_score(keys[r["id"]], 1, r["visible"])
                results.append({"id": r["id"], **details, "capped": r["capped"]})
    if len({r["id"] for r in results}) != len(keys) or len(results) != len(keys):
        raise ValueError("Incomplete panel")
    overall = {m: 100 * mean(r[m] for r in results) for m in ("em", "f1")}
    save(
        OUT / "coqa" / split / protocol / (arm + ".json"),
        {
            "n": len(results),
            "percent": overall,
            "scorer": SCORER,
            "scope": "Subset of first turns. Full visible delivery includes any partial text at the cap. Original publisher per-turn scoring, local subset and prompt, no official benchmark result.",
            "rows": results,
        },
    )
    print(arm, overall)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("--protocol", default="thinking")
    p.add_argument("--split", default="development")
    score(**vars(p.parse_args()))
