"""Replay public queue-level routing against the actual 4B direct answers."""

import hashlib

from loopqwen.io import digest, read, save
from scripts.generalist_material import OUT, ROOT
from scripts.generalist_operand_campaign import LONG
from scripts.generalist_operand_results import flags, paired_sources
from scripts.generalist_service_precision import ARM as BASE
from scripts.generalist_service_precision import batches
from scripts.generalist_service_retry import ARMS, CHOICES, FIRST
from scripts.generalist_service_retry import DEST as RETRY

DESIGN = ROOT / "larger-second-attempt.md"
DEST = OUT / "larger-second-attempt"
LARGE = "strong-q4"
RULES = ("length", "uncertainty", "fixed")


def price_ceiling(gains, durations, upfront, limit):
    """Find the cheapest seven-batch dispatch for each attainable rescue count."""
    costs = [{0: 0.0}] + [{} for _ in range(7)]
    for gain, seconds in zip(gains, durations, strict=True):
        for count in range(7, 0, -1):
            for old, spent in costs[count - 1].items():
                total = old + gain
                costs[count][total] = min(
                    costs[count].get(total, float("inf")), spent + seconds
                )
    if max(costs[7]) != sum(sorted(gains, reverse=True)[:7]):
        raise ValueError("Unpriced oracle disagrees with the seven largest batches")
    affordable = [g for g, t in costs[7].items() if t + upfront <= limit]
    return {
        "maximum_rescues": max(affordable) if affordable else None,
        "least_total_seconds_by_available_rescues": {
            str(g): upfront + t for g, t in sorted(costs[7].items())
        },
    }


def plan(arm):
    """Choose batches without reading the larger reader's outputs or any grades."""
    schedule = []
    for i, path in enumerate(sorted((FIRST / arm).glob("*.json"))):
        first = read(path)["rows"]
        ids = [r["id"] for r in first]
        check = read(CHOICES / arm / path.name)["rows"]
        if len(ids) != 8 or ids != [r["id"] for r in check]:
            raise ValueError(path)
        schedule.append(
            {
                "index": i,
                "ids": ids,
                "original": digest(path),
                "second_and_availability": digest(CHOICES / arm / path.name),
                "tokens": sum(len(r["ids"]) for r in first),
                "unusable": sum(not r["ready"][0] for r in check),
                "disagree": sum(
                    r["first"]["answer"].strip().casefold()
                    != r["second"]["answer"].strip().casefold()
                    for r in check
                ),
                "fixed_key": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
            }
        )
    if len(schedule) != 28:
        raise ValueError("Expected the complete public request queue")
    ranks = {
        "length": lambda b: (-b["tokens"], b["index"]),
        "uncertainty": lambda b: (
            -b["unusable"],
            -b["disagree"],
            -b["tokens"],
            b["index"],
        ),
        "fixed": lambda b: b["fixed_key"],
    }
    return schedule, {
        k: [b["index"] for b in sorted(schedule, key=key)[:7]]
        for k, key in ranks.items()
    }


def report():
    planned = {a: plan(a) for a in ARMS if a != "base"}
    choices = DEST / "selection.json"
    public = {
        "design": digest(DESIGN),
        "plans": {a: {"batches": s, "dispatch": d} for a, (s, d) in planned.items()},
    }
    if choices.exists() and read(choices) != public:
        raise ValueError("Prior dispatch changed")
    save(choices, public)
    larger = batches(LARGE, "development", "native-direct")
    rows = [read(p) for p in larger]
    if len(rows) != 28:
        raise ValueError("Incomplete practical reader")
    big = flags(LARGE, "native-direct")
    base = flags(BASE, LONG)
    results = {}
    for a, (schedule, dispatch) in planned.items():
        prior = flags(a, LONG)
        retry = read(RETRY / (a + ".json"))
        ready = set()
        oracle_gains = []
        usable_gains = []
        for block, raw in zip(schedule, rows, strict=True):
            if block["ids"] != [r["id"] for r in raw["rows"]]:
                raise ValueError("Stored decode batches have different orders")
            for r in raw["rows"]:
                if r["visible"].strip() and not r["capped"]:
                    ready.add(r["id"])
            oracle_gains.append(
                sum(big[k]["content"] and not prior[k]["content"] for k in block["ids"])
            )
            usable_gains.append(
                sum(
                    k in ready and big[k]["content"] and not prior[k]["content"]
                    for k in block["ids"]
                )
            )
        original = sum(z["content"] for z in prior.values())
        rules = {}
        for rule, indices in dispatch.items():
            selected = {k for i in indices for k in schedule[i]["ids"]} & ready
            served = {k: big[k] if k in selected else v for k, v in prior.items()}
            effects = {
                ctrl: {
                    m: paired_sources([(served, ref)], m)
                    for m in ("content", "exact", "finished_content")
                }
                for ctrl, ref in (("first", prior), ("base_q8", base))
            }
            seconds = (
                retry["service_seconds"]["first"]
                + rows[0]["load_seconds"]
                + sum(rows[i]["batch_seconds"] for i in indices)
            )
            if rule == "uncertainty":
                seconds += retry["service_seconds"]["second_only"]
            cmp = effects["base_q8"]["content"]
            rules[rule] = {
                "sent": 8 * len(indices),
                "used_larger": sorted(selected),
                "replayed_seconds": seconds,
                "effects": effects,
                "eligible_for_live_price": cmp["material"]
                and all(x["gain"] >= 0 for x in cmp["families"].values())
                and seconds <= 0.75 * 334.12,
            }
        results[a] = {
            "first": original,
            "large": sum(r["content"] for r in big.values()),
            "oracle_unrestricted": original + sum(oracle_gains),
            "oracle_seven_batches": original
            + sum(sorted(oracle_gains, reverse=True)[:7]),
            "oracle_seven_usable": original
            + sum(sorted(usable_gains, reverse=True)[:7]),
            "usable_seven_with_price": price_ceiling(
                usable_gains,
                [r["batch_seconds"] for r in rows],
                retry["service_seconds"]["first"] + rows[0]["load_seconds"],
                0.75 * 334.12,
            ),
            "rules": rules,
        }
    live = {
        k: all(r["rules"][k]["eligible_for_live_price"] for r in results.values())
        for k in RULES
    }
    save(
        DEST / "result.json",
        {
            "selection": digest(choices),
            "larger_batches": {str(p): digest(p) for p in larger},
            "readers": results,
            "replicated_replay_gate": live,
            "scope": "Real responses and summed batch times from separate runs on the same ordered open questions. Includes one measured 4B load. No live mixed-model throughput or memory measurement. Both oracles can see correctness.",
        },
    )
    for a, r in results.items():
        print(
            a,
            r["oracle_unrestricted"],
            r["oracle_seven_batches"],
            {
                k: (
                    v["effects"]["first"]["content"]["candidate"],
                    round(v["replayed_seconds"], 2),
                )
                for k, v in r["rules"].items()
            },
        )
    print(live)


if __name__ == "__main__":
    report()
