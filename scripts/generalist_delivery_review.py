"""Review completed authored work across both generation allowances with anonymous keys."""

import argparse
import json
from itertools import combinations

from loopqwen.io import digest, read, save
from scripts.generalist_delivery_data import DESIGN
from scripts.generalist_delivery_pairs import ACTORS, FOLDER
from scripts.generalist_direct_instruction_review import DESIGN as RUBRIC
from scripts.generalist_direct_instruction_review import LABELS, collect, summarize
from scripts.generalist_material import ROOT

ALLOWANCES = ("thinking", "thinking-long")
NEW = ROOT / "grounded-delivery-review.json"


def grades():
    reviewed = {}
    for path in (LABELS, ROOT / "sibling-instruction.json", NEW):
        if path.exists():
            data = read(path)
            if data.keys() & reviewed.keys():
                raise ValueError("Duplicate grade for a completed response")
            reviewed.update(data)
    return reviewed


def items(arms, start, count, protocols=ALLOWANCES):
    by_request = {}
    reviewed = grades()
    for protocol in protocols:
        packet, _, _ = collect(arms, protocol)
        for row in packet:
            key = row["request"]
            entry = by_request.setdefault(key, (row["prompt"], {}))
            entry[1].update(row["replies"])
    for ix, key in enumerate(sorted(by_request)):
        if start <= ix < start + count:
            prompt, candidates = by_request[key]
            unseen = sorted(candidates.keys() - reviewed.keys())
            if unseen:
                print(ix, prompt)
                for rid in unseen:
                    print(rid, json.dumps(candidates[rid], ensure_ascii=False))


def report():
    reviewed = grades()
    pairs = [(later, earlier) for earlier, later in combinations(ACTORS, 2)]
    all_keys = set()
    for protocol in ALLOWANCES:
        packet, assignments, inputs = collect(ACTORS, protocol)
        keys = {k for r in packet for k in r["replies"]}
        all_keys.update(keys)
        selected = {k: reviewed[k] for k in keys}
        counts, effects = summarize(packet, assignments, selected, pairs)
        save(
            FOLDER / ("writing-" + protocol + ".json"),
            dict(
                design=digest(DESIGN),
                rubric=digest(RUBRIC),
                grades={
                    str(p): digest(p)
                    for p in (LABELS, ROOT / "sibling-instruction.json", NEW)
                },
                inputs=inputs,
                counts=counts,
                effects=effects,
                assignments=assignments,
                scope="All 32 IFEval requests, completed visible answers, actor identities and rule scores withheld during review. Single automated reviewer. Exact duplicate texts for the same request share a grade across arms and allowances.",
            ),
        )
        print(protocol, counts)
    if read(NEW).keys() - all_keys:
        raise ValueError("Review includes a response outside the comparison")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("items", "report"))
    parser.add_argument("--arms", nargs="+", choices=ACTORS, default=ACTORS)
    parser.add_argument("--protocols", nargs="+", choices=ALLOWANCES, default=ALLOWANCES)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=32)
    args = parser.parse_args()
    if args.action == "report":
        report()
    else:
        items(args.arms, args.start, args.count, args.protocols)
