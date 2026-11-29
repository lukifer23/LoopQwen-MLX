"""Bounded learner roll-ins on fit-only word problems, with independently checked calculator gold."""

import argparse
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from loopqwen.calculator_tool import execute
from loopqwen.evaluation.mechanism import unpack
from loopqwen.identity import fingerprint
from loopqwen.io import digest, read, save
from loopqwen.research.cross_view_study import tokenizer
from scripts.loopqwen_v2_common import MODELS, REPORT
from scripts.loopqwen_v2_evaluate import generate
from scripts.loopqwen_v2_export import DEST
from scripts.loopqwen_v2_grade import reference, check_tool
from scripts.loopqwen_v2_panel import ROOT
from scripts.program_reasoning_material import ASDIV_SHA, ASDIV_URL, source


def freeze():
    raw = source("asdiv.xml", ASDIV_URL, ASDIV_SHA)
    old = unpack(Path("research/sources/loopqwen-v2/rows.json.gz"))
    tok = tokenizer({"checkpoint": str(MODELS / "base")})
    known = "\n".join(tok.decode(r["p"]).casefold() for r in old)
    pool = {}
    for r in ElementTree.parse(raw).iter("Problem"):
        body = r.findtext("Body")
        q = r.findtext("Question")
        formula = r.findtext("Formula") or ""
        if not body or not q or body.lower() in known:
            continue
        m = re.fullmatch(
            r"\s*([1-9]\d*)\s*([+*/-])\s*([1-9]\d*)\s*=\s*([1-9]\d*)\s*", formula
        )
        if not m:
            continue
        a, operator, b, result = m.groups()
        if a == b or not re.match(r"^" + result + r"\b", r.findtext("Answer", "")):
            continue
        expr = a + operator + b
        if execute([expr])[-1] != reference(expr) or reference(expr) != int(result):
            continue
        pool.setdefault(operator, []).append(
            dict(
                source="asdiv-" + r.attrib["ID"],
                variant="original",
                family="tools",
                question=body
                + " "
                + q
                + " Please use the calculator and give the answer.",
                rubric=r.findtext("Answer"),
                calc=dict(expression=expr, operands=[int(a), int(b)]),
                origin=r.attrib.get("Source"),
                operation=operator,
            )
        )
    rows = [
        r
        for op in "+-*/"
        for r in sorted(pool[op], key=lambda r: fingerprint([9181, r["source"]]))[:3]
    ]
    assert len({r["source"] for r in rows}) == 12
    path = ROOT / "learner-fit-only.json"
    if path.exists() and read(path) != rows:
        raise ValueError("Changed learner sources")
    save(path, rows)


def run():
    panel = ROOT / "learner-fit-only.json"
    assert read(REPORT / "screen-fit.json")["completed"]
    generate("learner-fit-only", "k2", DEST / "screen-k2", 512, False)
    events = []
    for r in read(panel):
        x = unpack(
            REPORT / "learner-fit-only/k2/512" / (r["source"] + "-original.json.gz")
        )
        out = x["outputs"][0]
        first = check_tool(r, out["turns"][:1], False)
        events.append(
            dict(
                source=r["source"],
                first_action_semantic=first["semantic_call"],
                first_reference=first["reference_seen"],
                status=out["status"],
                answer=out["answer"],
                actual_callbacks=len(x["callbacks"]),
                gold=r["rubric"],
            )
        )
    save(
        REPORT / "learner-fit-only/receipt.json",
        dict(
            panel=digest(panel),
            sources=events,
            first_action_evidence=any(r["first_action_semantic"] for r in events),
            max_sources=12,
            selection_scope="Fit-only. Never contributes to development or product grades.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "run"))
    if p.parse_args().action == "freeze":
        freeze()
    else:
        run()
