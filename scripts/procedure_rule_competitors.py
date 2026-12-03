"""Calibrate direct local readers on development before comparing complete new rulebooks."""

import argparse
import re
from loopqwen.io import read, save
from scripts.procedure_attempts import OUT, ROOT, BUDGET
from scripts.procedure_panel import Reader
from scripts.middle_depth_budget import worker


def predict(reader, w, e, q, template, guard):
    source, question = w["documents"][e], w["questions"][q]
    if template == "native":
        prompt = (
            source
            + "\n"
            + question.removesuffix("\nFINAL:")
            + " Return only the final station letter, with no explanation."
        )
        style, cap = "instruct", 96
    else:
        prompt = source + question
        style, cap = "completion", 6
    pred = reader.decode(prompt, style, cap, guard)
    m = re.fullmatch(r"([A-C])\.?", pred["delivered"].strip())
    return dict(
        world=w["id"],
        depth=w["depth"],
        edition=e,
        query=q,
        template=template,
        gold=w["answers"][e][q],
        correct=m is not None and m[1] == w["answers"][e][q],
        malformed=m is None,
        **pred,
    )


def run(arm, guard):
    reader = Reader(arm)
    development = read(ROOT / "rules-development.json")[:8]
    calibration = {}
    for t in ("completion", "native"):
        rows = [
            predict(reader, w, i % 2, (i // 2) % 2, t, guard)
            for i, w in enumerate(development)
        ]
        calibration[t] = dict(
            correct=sum(x["correct"] for x in rows),
            seconds=sum(x["seconds"] for x in rows),
            rows=rows,
        )
    selected = max(
        calibration,
        key=lambda t: (calibration[t]["correct"], -calibration[t]["seconds"]),
    )
    rows = []
    panel = read(ROOT / "rules-evaluation.json")[:8]
    for w in panel:
        for e in range(2):
            for q in range(2):
                rows.append(predict(reader, w, e, q, selected, guard))
    save(
        OUT / "rule-competitors" / (arm + ".json"),
        dict(
            identity=reader.identity,
            calibration=calibration,
            selected=selected,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("base", "instruct-4bit", "strong-4bit"))
    a = p.parse_args()
    with worker(
        "procedure", "rules-practical-" + a.arm, root=OUT, budgets=BUDGET
    ) as guard:
        run(a.arm, guard)
    if a.arm == "strong-4bit":
        from scripts.loopqwen_storage_usage import measure

        measure(OUT / "storage-with-strong.json")
