"""Score paired model attempts and prepare certified disagreement supervision."""

import time
from collections import Counter
from scripts.procedure_attempts import ROOT, OUT
from scripts.procedure_routing import accepts
from scripts.routing_successor_data import checked
from loopqwen.io import read, save, digest


def records(split):
    cases = read(ROOT / (split + ".json"))
    result = []
    for w in cases:
        key = w["id"]
        rows = {
            a: read(OUT / split / a / (key + ".json")) for a in ("k1", "base", "k2")
        }
        if any(r["id"] != key or r["group"] != w["group"] for r in rows.values()):
            raise ValueError(key)
        a = rows["k1"]["results"]["answer"]
        b = rows["base"]["results"]["trace"]
        picks = {mode: p["pick"] for mode, p in rows["k1"]["results"].items()}
        picks.update(trace=b["pick"], recurrent=rows["k2"]["results"]["answer"]["pick"])
        start = time.perf_counter()
        verified = {
            name: accepts(w["instance"], b["trace"], b["pick"], full)
            for name, full in (("first", False), ("full", True))
        }
        verify_seconds = time.perf_counter() - start
        picks.update(
            {name: b["pick"] if ok else a["pick"] for name, ok in verified.items()}
        )
        start = time.perf_counter()
        gold = checked(w["instance"])["endpoint"]["label"]
        solver_seconds = time.perf_counter() - start
        picks["executable"] = gold
        assert gold == w["gold"]
        result.append(
            dict(
                id=key,
                group=w["group"],
                depth=w["depth"],
                tokens=a["prompt_tokens"],
                gold=gold,
                picks=picks,
                accept=verified,
                verify_seconds=verify_seconds,
                solver_seconds=solver_seconds,
                seconds={
                    **{m: p["seconds"] for m, p in rows["k1"]["results"].items()},
                    "trace": b["seconds"],
                    "recurrent": rows["k2"]["results"]["answer"]["seconds"],
                },
            )
        )
    return result


def main():
    for split in ("mining", "routing-dev"):
        rs = records(split)
        n = sum(r["accept"]["first"] for r in rs)
        longest = {
            r["id"] for r in sorted(rs, key=lambda r: (-r["tokens"], r["id"]))[:n]
        }
        for r in rs:
            r["picks"]["longest"] = r["picks"][
                "trace" if r["id"] in longest else "answer"
            ]
        summary = {}
        for d in (0, 2, 3, 4):
            selected = [r for r in rs if d == 0 or d == r["depth"]]
            for mode in selected[0]["picks"]:
                stats = Counter()
                for r in selected:
                    a = r["picks"]["answer"] == r["gold"]
                    b = r["picks"][mode] == r["gold"]
                    stats["correct"] += b
                    stats["rescued"] += b and not a
                    stats["spoiled"] += a and not b
                    stats["both_wrong"] += not a and not b
                    stats["retained_correct"] += a and b
                    stats["malformed"] += r["picks"][mode] is None
                    stats["n"] += 1
                summary[f"{d}/{mode}"] = stats
        save(OUT / (split + "-summary.json"), dict(rows=rs, summary=summary))
    worlds = {w["id"]: w for w in read(ROOT / "mining.json")}
    accepted = []
    for r in records("mining"):
        a, b = [r["picks"][k] for k in ("answer", "trace")]
        if a != b and r["gold"] in (a, b):
            w = worlds[r["id"]]
            accepted.append(
                dict(
                    id=w["id"],
                    doc=w["prompt"],
                    question=f"Proposal 1: {a}\nProposal 2: {b}\nVerified final station:",
                    answer=r["gold"],
                    keep=a == r["gold"],
                )
            )
    if not accepted:
        raise ValueError("no certified training disagreements")
    train = read(ROOT / "fit.json")
    for i, row in enumerate(accepted):
        train[8 * i + 7] = row
    save(ROOT / "matched-training.json", train)
    save(
        OUT / "accepted.json",
        dict(rows=accepted, sha256=digest(ROOT / "matched-training.json")),
    )


if __name__ == "__main__":
    main()
