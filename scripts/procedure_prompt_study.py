"""Independent prompt calibration and common-template sensitivity at a fixed output cap."""

import argparse
from scripts.procedure_panel import Reader
from scripts.procedure_attempts import OUT, BUDGET
from scripts.procedure_mixture import policy_case
from scripts.middle_depth_budget import worker
from loopqwen.io import save


def run(reader, guard):
    result = {}
    for stage, count in (("calibration", 8), ("sensitivity", 4)):
        output = {}
        for template in ("completion", "instruct", "format-instruct"):
            rows = []
            for i in range(count):
                editions = policy_case("prompt-study-" + stage, i)
                for e, p in enumerate(editions):
                    for q, ans in enumerate(p["answers"]):
                        if stage == "calibration" and (e != i % 2 or q != i // 2 % 2):
                            continue
                        prompt = p["document"] + "\n" + ans["question"] + ". Decision?"
                        if template == "format-instruct":
                            prompt += " Reply with exactly accept or decline and no other text."
                        if template == "completion":
                            prompt += "\nAnswer:"
                        pred = reader.decode(
                            prompt,
                            "completion" if template == "completion" else "instruct",
                            48,
                            guard,
                        )
                        rows.append(
                            dict(
                                world=i,
                                edition=e,
                                query=q,
                                gold=ans["action"],
                                correct=pred["delivered"].lower().strip().rstrip(".")
                                == ans["action"],
                                **pred,
                            )
                        )
            output[template] = dict(
                correct=sum(r["correct"] for r in rows),
                n=len(rows),
                seconds=sum(r["seconds"] for r in rows),
                rows=rows,
            )
        if stage == "calibration":
            result["selected"] = max(
                output, key=lambda k: (output[k]["correct"], -output[k]["seconds"])
            )
        result[stage] = output
    save(OUT / "prompt-calibration" / (reader.arm + ".json"), result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    a = p.parse_args()
    with worker(
        "procedure", "prompt-study-" + a.arm, root=OUT, budgets=BUDGET
    ) as guard:
        run(Reader(a.arm), guard)
