"""Replay live observations and measure which stages of each tool job completed."""

import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from loopqwen.evaluation.mechanism import unpack
from loopqwen.io import read, save, digest
from scripts.loopqwen_v2_common import REPORT
from scripts.loopqwen_v2_evaluate import catalog
from scripts.loopqwen_v2_grade import semantic
from scripts.loopqwen_v2_panel import ROOT


def stages(split, arms):
    plan = {
        r["source"]: r for r in read(ROOT / (split + ".json")) if r["family"] == "tools"
    }
    scores = read(REPORT / split / ("-".join(arms)) / "scores.json")
    records = []
    with TemporaryDirectory() as tmp:
        for s in scores:
            if s["family"] != "tools":
                continue
            x = unpack(
                REPORT / split / s["arm"] / "512" / (s["source"] + "-original.json.gz")
            )
            case = plan[s["source"]]
            providers = {t.name: t for t in catalog(case, Path(tmp))}
            for j, (out, grade) in enumerate(
                zip(x["outputs"], s["grades"], strict=True)
            ):
                trace = []
                spec = case.get("calc") if j == 0 else case["follow"]
                for t in out["turns"]:
                    calls = t.get("calls", [t["call"]] if "call" in t else [])
                    obs = t.get(
                        "observations", [t["observation"]] if "observation" in t else []
                    )
                    if not obs:
                        continue
                    for call, observed in zip(calls, obs, strict=True):
                        name = call["name"]
                        args = call["arguments"]
                        try:
                            replayed = providers[name].callback(**args)
                        except Exception as e:
                            replayed = {"error": type(e).__name__}
                        if replayed != observed:
                            raise ValueError("Live observation replay mismatch")
                        if spec:
                            expression = " ".join(args.get("steps", []))
                            numbers = {
                                int(n)
                                for n in re.findall(
                                    r"(?<![.\w])\d+(?![.\w])", expression
                                )
                            }
                            operands = set(spec["operands"])
                            # For negative signed operands the literal's magnitude is counted.
                            recall = all(abs(n) in numbers for n in operands)
                            relation = name == "calculate" and semantic(args, spec)
                        else:
                            c = case["csv"]
                            recall = args.get("key") == c["key"]
                            relation = (
                                name == "csv_lookup"
                                and args.get("key_column") == c["column"]
                                and args.get("value_column") == c["target"]
                            )
                        trace.append(
                            dict(
                                call=call,
                                observation=observed,
                                reference_replayed=True,
                                requested_operands_or_key_present=recall,
                                relation_and_call=relation,
                            )
                        )
                records.append(
                    dict(
                        source=s["source"],
                        arm=s["arm"],
                        exchange=j,
                        callbacks=trace,
                        any_operands_or_key=any(
                            a["requested_operands_or_key_present"] for a in trace
                        ),
                        any_relation_and_call=any(
                            a["relation_and_call"] for a in trace
                        ),
                        **grade,
                        job=s["success"],
                    )
                )
    save(
        REPORT / split / ("-".join(arms)) / "tool-stages.json",
        dict(
            records=records,
            definition="Operand presence checks literal source quantities in executed calculator programs or the lookup key. The semantic call check also intervenes on operands. Each observation is replayed through the local provider.",
        ),
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split")
    p.add_argument("arms", nargs=2)
    a = p.parse_args()
    stages(a.split, a.arms)
