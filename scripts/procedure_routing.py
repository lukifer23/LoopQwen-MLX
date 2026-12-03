"""Recompute R1 selectors from the public graph and the two raw completions."""

from collections import defaultdict
from scripts.routing_successor_data import OUT as R1, rows, score
from loopqwen.io import read, save
from pathlib import Path

OUT = Path("docs/measurements/procedure")


def accepts(instance, trace, endpoint, full):
    labels = instance["nodes"]
    moves = instance["moves"]
    n = len(moves) if full else 1
    if endpoint is None or len(trace) < n + 1 or trace[0] != labels[instance["start"]]:
        return False
    if (
        len(trace) != len(moves) + 1
        or trace[-1] != endpoint
        or any(x not in labels for x in trace)
    ):
        return False
    edges = {(labels[e["from"]], e["on"]): labels[e["to"]] for e in instance["edges"]}
    return all(edges.get((trace[i], moves[i])) == trace[i + 1] for i in range(n))


def analyze():
    folder = R1 / "stock-confirmation"
    by_arm = {}
    for arm in ("k1", "base"):
        by_arm[arm] = {}
        for f in (folder / arm).glob("*.json"):
            r = read(f)
            if r["id"] != f.stem or r["id"] in by_arm[arm]:
                raise ValueError(f"invalid request key in {f}")
            by_arm[arm][r["id"]] = r
    world = {
        r["id"]: r
        for split, d in (("primary", 3), ("wording", 3), ("unseen", 4))
        for r in rows(split)
        if r["depth"] == d
    }
    if world.keys() != by_arm["k1"].keys() or world.keys() != by_arm["base"].keys():
        raise ValueError("incomplete exact-ID join")
    joined = defaultdict(list)
    for key, r in world.items():
        short = by_arm["k1"][key]["results"]["answer"]
        long = by_arm["base"][key]["results"]["trace"]
        a, b = [
            score(p["text"], r["instance"]["nodes"], r["trace"]) for p in (short, long)
        ]
        picks = {
            name: b["pick"]
            if accepts(r["instance"], b["trace"], b["pick"], full)
            else a["pick"]
            for name, full in (("first", False), ("full", True))
        }
        joined[by_arm["k1"][key]["split"]].append(
            dict(
                id=key,
                group=r["group"],
                short=a["correct"],
                trace=b["correct"],
                oracle_union=a["correct"] or b["correct"],
                exact_path=b["trace_exact"],
                short_malformed=a["pick"] is None,
                trace_malformed=b["pick"] is None,
                short_seconds=short["seconds"],
                trace_seconds=long["seconds"],
                **{k: v == r["gold"] for k, v in picks.items()},
            )
        )
    summary = {
        s: dict(
            n=len(rs),
            worlds=len({r["group"] for r in rs}),
            **{k: sum(r[k] for r in rs) for k in rs[0] if k not in ("group", "id")},
        )
        for s, rs in joined.items()
    }
    save(OUT / "archived-selector.json", dict(summary=summary, joined=joined))
    print(summary)


if __name__ == "__main__":
    analyze()
