"""Mask document trajectories for descriptive evidence, relation and operand judgments."""

import argparse
from pathlib import Path
from collections import defaultdict
from loopqwen.evaluation.mechanism import unpack
from loopqwen.identity import fingerprint
from loopqwen.io import read, save, digest
from scripts.loopqwen_v2_common import REPORT
from scripts.loopqwen_v2_panel import ROOT


def audit(split):
    out = REPORT / split / "base-k2"
    plan = {(r["source"], r["variant"]): r for r in read(ROOT / (split + ".json"))}
    oracle = read(ROOT / (split + "-oracle.json"))
    packet = {}
    links = []
    for score in read(out / "scores.json"):
        if score["family"] != "documents":
            continue
        src, v, arm = score["source"], score["variant"], score["arm"]
        x = unpack(REPORT / split / arm / "512" / f"{src}-{v}.json.gz")
        r = plan[src, v]
        turn = x["outputs"][0]["turns"][-1]
        text = turn["raw"].replace("<|im_end|>", "").strip()
        entry = dict(
            question=r["question"],
            facts=oracle[src + "-" + v],
            required=r["rubric"],
            generation=text,
        )
        key = fingerprint(entry)[:16]
        packet[key] = entry
        links.append(
            dict(arm=arm, source=src, variant=v, key=key, supported=score["success"])
        )
    save(out / "document-stage-masked.json", dict(sorted(packet.items())))
    grades = out / "document-stage-judgments.json"
    if not grades.exists():
        return
    labels = read(grades)
    assert set(labels) == set(packet)
    for r in links:
        recall, relation, operands, note = labels[r["key"]]
        r.update(
            evidence_recalled=bool(recall),
            correct_relation=bool(relation),
            correct_operands_or_condition=bool(operands),
            evidence=note,
        )
    save(
        out / "document-stages.json",
        dict(
            scope="Descriptive diagnostic. Read generated thinking and visible output. Recall requires the needed source facts; relation requires the requested operation or rule; operands/condition require the relevant facts in their correct roles in that operation. Primary credit requires the supported delivered answer.",
            items=links,
            judgments=digest(grades),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split")
    audit(p.parse_args().split)
