"""Diagnose response-order effects in the frozen local judge's calibration probabilities."""

import math
from collections import Counter

from loopqwen.io import digest, read, save
from scripts.generalist_material import OUT


def summarize():
    source = OUT / "judgments/calibration.json"
    report = read(source)
    records = []
    choices = Counter()
    for row in report["rows"]:
        direct, reverse = row["direct"], row["reversed"]
        choices[direct["choice"] + "/" + reverse["choice"]] += 1

        def odds(v):
            a, b, _ = v["prob"]
            return math.log(a / b)

        forward, back = odds(direct), odds(reverse)
        records.append(
            {
                "id": row["id"],
                "expected": row["expected"],
                "order_averaged_log_odds_for_original_A": (forward - back) / 2,
                "position_log_odds_for_first": (forward + back) / 2,
            }
        )
    decisions = [r for r in records if r["expected"] != "T"]
    ties = [r for r in records if r["expected"] == "T"]
    supported = sum(
        (
            r["order_averaged_log_odds_for_original_A"] > 0
            if r["expected"] == "A"
            else r["order_averaged_log_odds_for_original_A"] < 0
        )
        for r in decisions
    )
    result = {
        "source": digest(source),
        "counts": dict(choices),
        "separated_decisive": supported,
        "decisive": len(decisions),
        "ties": len(ties),
        "rows": records,
        "scope": "Post hoc signed A/B log-odds sensitivity on the calibration examples. The order average cancels a fixed position intercept. The diagnostic has no tie prediction and did not grade field responses. The original decision rule and failed calibration stand.",
    }
    save(OUT / "judgments/order-effect.json", result)
    print(result["counts"], supported, len(decisions), len(ties))


if __name__ == "__main__":
    summarize()
