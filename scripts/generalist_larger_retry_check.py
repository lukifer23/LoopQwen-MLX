"""Independently enumerate every seven-batch dispatch, using only finished larger answers."""

from itertools import batched, combinations
from math import ceil, comb

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_larger_retry import BASE, DEST, LARGE
from scripts.generalist_operand_campaign import LONG
from scripts.generalist_operand_results import flags
from scripts.generalist_service_precision import batches
from scripts.generalist_service_retry import DEST as RETRY


def check():
    src = DEST / "result.json"
    raw = [read(p) for p in batches(LARGE, "development", "native-direct")]
    big = flags(LARGE, "native-direct")
    nbase = sum(r["content"] for r in flags(BASE, LONG).values())
    records = {}
    for arm, report in read(src)["readers"].items():
        first = flags(arm, LONG)
        upfront = (
            read(RETRY / (arm + ".json"))["service_seconds"]["first"]
            + raw[0]["load_seconds"]
        )
        costs = np.array([r["batch_seconds"] for r in raw])
        gains = np.array(
            [
                sum(
                    bool(z["visible"].strip())
                    and not z["capped"]
                    and big[z["id"]]["content"]
                    and not first[z["id"]]["content"]
                    for z in b["rows"]
                )
                for b in raw
            ]
        )
        count, affordable, best, best_time = 0, 0, -1, float("inf")
        for group in batched(combinations(range(28), 7), 8192):
            indices = np.asarray(group)
            seconds = costs[indices].sum(1) + upfront
            feasible = seconds <= 0.75 * 334.12
            benefit = gains[indices].sum(1)
            count += len(indices)
            affordable += int(feasible.sum())
            if feasible.any():
                net = int(benefit[feasible].max())
                price = float(seconds[feasible & (benefit == net)].min())
                if net > best:
                    best, best_time = net, price
                elif net == best:
                    best_time = min(best_time, price)
        dynamic = report["usable_seven_with_price"]
        if (
            count != comb(28, 7)
            or best != dynamic["maximum_rescues"]
            or not np.isclose(
                best_time,
                dynamic["least_total_seconds_by_available_rescues"][str(best)],
                rtol=0,
                atol=1e-6,
            )
        ):
            raise ValueError("Exhaustive queues differ from the dynamic program")
        records[arm] = {
            "enumerated": count,
            "within_time": affordable,
            "ceiling": report["first"] + best,
            "cheapest_at_ceiling": best_time,
            "base_q8": nbase,
            "minimum_material": nbase + ceil(0.05 * len(first)),
        }
    save(
        DEST / "exhaustive-price.json", {"raw_scores": digest(src), "readers": records}
    )
    print(records)


if __name__ == "__main__":
    check()
