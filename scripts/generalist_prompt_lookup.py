"""Count causal text-draft matches on archived greedy outputs, including hybrid cache repairs."""

from collections import Counter, defaultdict

from loopqwen.io import digest, read, save
from loopqwen.prompt_lookup import History
from scripts.generalist_material import DATA, OUT, ROOT


def replay(prompt, generated, cap, stops):
    # The archive omits the terminal stop ID. Either deployed stop is a match
    # for this observationally identical terminal action.
    actual = generated if len(generated) == cap else [*generated, None]
    history = History(prompt)
    history.extend(actual[:1])
    n = 1  # common prefill has predicted the first token
    counts = Counter(
        requests=1,
        visible_or_thought_tokens=len(generated),
        ordinary_calls=len(actual) - 1,
    )
    while n < len(actual):
        draft = history.draft(min(4, cap - n))
        counts["verify_calls"] += 1
        counts["target_input_positions"] += len(draft) + 1
        counts["drafted_tokens"] += len(draft)
        accepted = 0
        for proposed, recorded in zip(draft, actual[n:]):
            if proposed != recorded and not (recorded is None and proposed in stops):
                break
            accepted += 1
        counts["accepted_tokens"] += accepted
        if accepted < len(draft):
            counts["repair_calls"] += 1
            counts["target_input_positions"] += 1 + accepted
        arrived = actual[n : n + accepted + 1]
        history.extend(arrived)
        n += len(arrived)
    return counts


def measure():
    panel = DATA / "development.json"
    pin = read(ROOT / "panels.json")["splits"]["development"]["sha256"]
    if digest(panel) != pin:
        raise ValueError("Development cohort changed")
    cohort = read(panel)
    totals = {}
    for arm in ("base", "preference-12031-2048-q8", "preference-28019-2048-q8"):
        folder = OUT / "generation/development/thinking/batch-8" / arm
        files = sorted(folder.glob("*.json"))
        ledger = []
        groups = defaultdict(Counter)
        for p in files:
            packet = read(p)
            if packet["identity"]["cohort"] != pin:
                raise ValueError(p)
            for row in packet["rows"]:
                item = cohort[len(ledger)]
                if (row["id"], row["prompt_tokens"], row["capped"]) != (
                    item["id"],
                    len(item["prompt_ids"]),
                    len(row["ids"]) == item["cap"],
                ):
                    raise ValueError(row["id"])
                counts = replay(
                    item["prompt_ids"],
                    row["ids"],
                    item["cap"],
                    packet["identity"]["stops"],
                )
                groups[item["family"]].update(counts)
                ledger.append({"id": row["id"], **counts})
        if len(ledger) != len(cohort) or len(ledger) != 224:
            raise ValueError("Incomplete panel")
        total = sum(groups.values(), Counter())
        ratio = (total["verify_calls"] + total["repair_calls"]) / total[
            "ordinary_calls"
        ]
        totals[arm] = {
            "request_level": ledger,
            "by_family": dict(groups),
            "total": total,
            "sequential_call_reduction": 1 - ratio,
            "source_packets": {p.name: digest(p) for p in files},
        }
        print(arm, dict(total), "reduction", 1 - ratio)
    eligible = all(
        t["sequential_call_reduction"] >= 0.15 for a, t in totals.items() if a != "base"
    )
    save(
        OUT / "prompt-lookup.json",
        {
            "design": digest(ROOT / "prompt-lookup.md"),
            "cohort": pin,
            "arms": totals,
            "run_native_timing": eligible,
            "accounting": "One common prefill omitted. Width-one target call counts from original width-eight trajectories; every rejected block incurs a repair. Wall-time saving requires actual native timing.",
        },
    )


if __name__ == "__main__":
    measure()
