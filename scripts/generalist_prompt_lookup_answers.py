"""Score the delivered answers when native block verification changes the token stream."""

import argparse
from itertools import takewhile

from mlx_lm.tokenizer_utils import load

from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_content import content
from scripts.generalist_material import DATA, OUT
from scripts.generalist_score import grade, instruction_flags


def score(arm):
    path = OUT / "prompt-lookup" / (arm + ".json")
    native = read(path)
    if native["summary"]["requests"] != 28 or native["identity"]["cohort"] != digest(
        DATA / "development.json"
    ):
        raise ValueError("Incomplete native run")
    tok = load(local_snapshot())
    cases = {r["id"]: r for r in read(DATA / "development.json")}
    rows = []
    instructions = []
    for key, r in native["requests"].items():
        q = cases[key]
        ordinary, lookup = [r[mode]["tokens"] for mode in ("ordinary", "lookup")]
        row = {
            "id": key,
            "family": q["family"],
            "identical": ordinary == lookup,
            "common_generated_prefix": sum(
                1
                for _ in takewhile(
                    lambda pair: pair[0] == pair[1], zip(ordinary, lookup)
                )
            ),
        }
        for mode in ("ordinary", "lookup", "installed"):
            item = r[mode]
            text = item["text"] if mode == "installed" else tok.decode(item["tokens"])
            final = text.partition("</think>")[2].strip()
            row[mode] = {"visible": final, "finished": item["finished"]}
            if q["grader"] == "ifeval":
                instructions.append({"gold": q["gold"], "answer": final})
            else:
                row[mode].update(
                    exact=item["finished"] and grade(q, final), screen=content(q, final)
                )
        rows.append(row)
    flags = iter(instruction_flags(instructions))
    for r in rows:
        for m in ("ordinary", "lookup", "installed"):
            s = r[m]
            if "exact" not in s:
                yes = next(flags)
                s.update(exact=yes and s["finished"], screen=yes)
    if next(flags, None) is not None:
        raise ValueError("Instruction rows differ")
    scores = {
        m: {k: sum(r[m][k] for r in rows) for k in ("exact", "screen", "finished")}
        for m in ("ordinary", "lookup", "installed")
    }
    paired = {
        m: {
            "rescued": sum(r["lookup"]["exact"] and not r[m]["exact"] for r in rows),
            "spoiled": sum(r[m]["exact"] and not r["lookup"]["exact"] for r in rows),
            "same_visible": sum(
                r[m]["visible"] == r["lookup"]["visible"] for r in rows
            ),
        }
        for m in ("ordinary", "installed")
    }
    save(
        OUT / "prompt-lookup" / (arm + "-answers.json"),
        {"native": digest(path), "counts": scores, "paired": paired, "requests": rows},
    )
    print(arm, scores, paired)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm")
    score(cli.parse_args().arm)
