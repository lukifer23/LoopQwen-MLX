"""Execute the model's own final arithmetic when its displayed answer commits to that equation."""

import argparse
from collections import Counter
from fractions import Fraction

from loopqwen.calculation_evidence import proposed
from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_score import grade


def audit(arm):
    pin = read(ROOT / "panels.json")["splits"]["development"]["sha256"]
    src = DATA / "development.json"
    if digest(src) != pin:
        raise ValueError(src)
    cohort = {
        r["id"]: r
        for r in read(src)
        if r["family"] in {"financial-reports", "grade-school-math"}
    }
    generated = {}
    hashes = {}
    for path in sorted(
        (OUT / "generation/development/thinking/batch-8" / arm).glob("*.json")
    ):
        b = read(path)
        if b["identity"]["cohort"] != pin:
            raise ValueError(path)
        hashes[path.name] = digest(path)
        for r in b["rows"]:
            if r["id"] in cohort:
                if r["id"] in generated:
                    raise ValueError(r["id"])
                generated[r["id"]] = r
    if generated.keys() != cohort.keys():
        raise ValueError("Incomplete numeric cohorts")
    counts = Counter()
    rows = []
    for key, q in cohort.items():
        r = generated[key]
        yes = bool(grade(q, r["visible"]) and not r["capped"])
        eq = proposed(r["text"], r["visible"]) if not r["capped"] else None
        correct = yes
        if eq and not eq["rounding_compatible"]:
            amount = float(Fraction(eq["displayed_value"]))
            revised = format(amount, ".12f").rstrip("0").rstrip(".") or "0"
            revised += " " + (eq["unit"] or "")
            correct = grade(q, revised)
        counts.update(
            {
                "requests": 1,
                "original": yes,
                "completes_with_supported_equation": eq is not None,
                "arithmetic_outside_rounding": bool(
                    eq and not eq["rounding_compatible"]
                ),
                "rescued": correct and not yes,
                "spoiled": yes and not correct,
                "revised_correct": correct,
            }
        )
        rows.append(
            {
                "id": key,
                "completed": not r["capped"],
                "original": yes,
                "equation": eq,
                "revised": correct,
            }
        )
    save(
        OUT / "calculation-audit" / (arm + ".json"),
        {
            "scope": "Post hoc development diagnostic. Use only a completed visible equation or a standalone amount agreeing with the final hidden equation. Treat a top-level ratio with a percent sign as a fraction to be converted to percent. Round to the model's displayed places. Replace the amount only when the discrepancy exceeds half the last displayed unit. Preserve original delivery elsewhere. Primary exact numeric scorer ignores unit text. No inference-speed or deployed-model claim.",
            "panel": pin,
            "raw": hashes,
            "summary": dict(counts),
            "rows": rows,
        },
    )
    print(arm, dict(counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+")
    for name in p.parse_args().arms:
        audit(name)
