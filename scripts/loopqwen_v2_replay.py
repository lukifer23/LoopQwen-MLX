"""Independently install the shipped wheels and compare every token and callback."""

import argparse
from loopqwen.evaluation.mechanism import unpack
from loopqwen.io import digest, save
from scripts.loopqwen_v2_common import REPORT, MODELS
from scripts.loopqwen_v2_export import cli, DEST


def content(row):
    return [
        row["answer"],
        row["status"],
        [
            [
                t.get(k)
                for k in (
                    "prompt_ids",
                    "token_ids",
                    "call",
                    "calls",
                    "observation",
                    "observations",
                )
            ]
            for t in row["turns"]
        ],
    ]


def verify(branch):
    split = "dev" if branch == "screen" else branch
    source = "fabric" if branch == "screen" else "freight"
    results = {}
    for arm in ("base", "k2"):
        path = REPORT / split / arm / "512" / (source + "-original.json.gz")
        x = unpack(path)
        tag = f"{branch}-{arm}-{source}"
        cold = cli(
            MODELS / "base" if arm == "base" else DEST / f"{branch}-{arm}",
            tag,
            "verify",
            *x["prompts"],
        )
        exchanges = cold["exchanges"]
        match = [
            content(o) == content(e)
            for o, e in zip(x["outputs"], exchanges, strict=True)
        ]
        results[arm] = dict(
            matches=match,
            reference=digest(path),
            installed=digest(REPORT / "cli" / (tag + ".json")),
            generated=sum(len(t["token_ids"]) for o in exchanges for t in o["turns"]),
            callbacks=sum(
                len(t.get("observations", [])) + int("observation" in t)
                for o in exchanges
                for t in o["turns"]
            ),
        )
    passed = all(all(r["matches"]) for r in results.values())
    save(
        REPORT / "cli" / (branch + "-pair.json"),
        dict(passed=passed, arms=results, source=source),
    )
    if not passed:
        raise ValueError("Installed replay differs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("branch", choices=("screen", "correction"))
    verify(p.parse_args().branch)
