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


def suite(rehearsal, scale=False, modulation=False):
    if modulation:
        from scripts.generalist_modulation_fit import ARMS, DESIGN as design, DEST
        from scripts.generalist_service_precision import ARM as quantized_base
        from scripts.generalist_service_scale_fit import PARENT

        return (("base", PARENT, *ARMS, quantized_base), ("thinking-long-calculator",), DEST,
                design, ROOT / "modulation-writing.json")
    if scale:
        from scripts.generalist_service_scale_fit import ARMS, FOLDER, PARENT

        return (("base", PARENT, *ARMS), ("thinking-long-calculator",), FOLDER,
                ROOT / "scale-writing.md", ROOT / "scale-writing.json")
    if rehearsal:
        from scripts.generalist_anchor_data import ACTORS as continuations, FOLDER as folder
        from scripts.generalist_calculator_results import PARENT
        from scripts.generalist_rehearsal_repeat import ARM

        return (("base", PARENT, *continuations, ARM), ("thinking",), folder,
                ROOT / "rehearsal-writing.md", ROOT / "rehearsal-writing.json")
    return ACTORS, ALLOWANCES, FOLDER, DESIGN, NEW


def grade_paths(latest):
    paths = (LABELS, ROOT / "sibling-instruction.json", NEW)
    if latest == ROOT / "modulation-writing.json":
        return (*grade_paths(ROOT / "scale-writing.json"), latest)
    if latest == ROOT / "scale-writing.json":
        return (*paths, ROOT / "rehearsal-writing.json", latest)
    return paths if latest == NEW else (*paths, latest)


def grades(latest=NEW):
    reviewed = {}
    for path in grade_paths(latest):
        if path.exists():
            data = read(path)
            if data.keys() & reviewed.keys():
                raise ValueError("Duplicate grade for a completed response")
            reviewed.update(data)
    return reviewed


def items(arms, start, count, protocols=ALLOWANCES, latest=NEW):
    by_request = {}
    reviewed = grades(latest)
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


def report(rehearsal=False, scale=False, modulation=False):
    arms, protocols, folder, design, latest = suite(rehearsal, scale, modulation)
    reviewed = grades(latest)
    pairs = [(later, earlier) for earlier, later in combinations(arms, 2)]
    all_keys = set()
    for protocol in protocols:
        packet, assignments, inputs = collect(arms, protocol)
        keys = {k for r in packet for k in r["replies"]}
        all_keys.update(keys)
        selected = {k: reviewed[k] for k in keys}
        counts, effects = summarize(packet, assignments, selected, pairs)
        save(
            folder / ("writing-" + protocol + ".json"),
            dict(
                design=digest(design),
                rubric=digest(RUBRIC),
                grades={
                    str(p): digest(p)
                    for p in grade_paths(latest)
                },
                inputs=inputs,
                counts=counts,
                effects=effects,
                assignments=assignments,
                scope="All 32 IFEval requests, completed visible answers, actor identities and rule scores withheld during review. Single automated reviewer. Exact duplicate texts for the same request share a grade across arms and allowances.",
            ),
        )
        print(protocol, counts)
    if read(latest).keys() - all_keys:
        raise ValueError("Review includes a response outside the comparison")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("items", "report"))
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--rehearsal", action="store_true")
    study.add_argument("--scale", action="store_true")
    study.add_argument("--modulation", action="store_true")
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--protocols", nargs="+", choices=(*ALLOWANCES, "thinking-long-calculator"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=32)
    args = parser.parse_args()
    arms, protocols, _, _, latest = suite(args.rehearsal, args.scale, args.modulation)
    if set(args.arms or ()) - set(arms) or set(args.protocols or ()) - set(protocols):
        parser.error("Reader or allowance outside selected review")
    if args.action == "report":
        report(args.rehearsal, args.scale, args.modulation)
    else:
        items(args.arms or arms, args.start, args.count, args.protocols or protocols, latest)
