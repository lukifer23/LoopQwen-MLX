"""Independent full-history routing worlds and strict final-line/trace scoring."""

import copy
import json
import random
import re
from pathlib import Path
from loopqwen.v3 import corpus, diagset, native, render, worlds
from scripts.loopqwen_n1 import exemplars
from scripts.native_handoff_panel import identity

ROOT = Path("research/diagnostics/routing-successor")
OUT = Path("docs/measurements/routing-successor")


def checked(inst):
    a = worlds.execute(inst)
    b = worlds.execute_alt(inst)
    if (
        not a["ok"]
        or not b["ok"]
        or a["states"] != b["states"]
        or a["endpoint"] != b["endpoint"]
    ):
        raise ValueError("solver disagreement")
    return a


def reversal(inst, rng):
    rev = list(reversed(inst["moves"]))
    if len(rev) < 2 or rev == inst["moves"]:
        return None
    node = inst["start"]
    for m in rev:
        dest = next(
            (r["to"] for r in inst["edges"] if (r["from"], r["on"]) == (node, m)), None
        )
        if dest is None:
            dest = rng.choice([x for x in range(len(inst["nodes"])) if x != node])
            inst["edges"].append({"from": node, "on": m, "to": dest})
        node = dest
    reverse = dict(inst, moves=rev)
    return (
        reverse if checked(reverse)["endpoint"] != checked(inst)["endpoint"] else None
    )


def generate(tag, depth, count, banned):
    rows = []
    rng = random.Random(f"r1-A12-{tag}-{depth}")
    for i in range(count):
        while True:
            c = worlds.make("routing", rng, depth)
            if not c:
                continue
            inst = c["instance"]
            reverse = None
            if i % 4 == 0 and depth > 1:
                reverse = reversal(inst, rng)
                if reverse is None:
                    continue
            g = corpus.structural_group(c)
            if g not in banned:
                break
        banned.add(g)
        for variant, x in [("original", inst)] + (
            [("reversed", reverse)] if reverse else []
        ):
            answer = checked(x)
            style = "chatty" if tag == "wording" else "work_order"
            doc = render.prompt(x, style)
            row = dict(
                group=g,
                depth=depth,
                variant=variant,
                style=style,
                instance=x,
                prompt=doc,
                trace=[x["nodes"][x["start"]]] + [r["label"] for r in answer["states"]],
                gold=answer["endpoint"]["label"],
            )
            rows.append(dict(id=tag + "-" + identity(row), **row))
    return rows


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    banned, _ = diagset.prior_groups_and_effective()
    for tag, count in [
        ("development", 12),
        ("primary", 48),
        ("wording", 24),
        ("unseen", 24),
        ("training", 320),
    ]:
        rs = sum(
            (
                generate(tag, d, count, banned)
                for d in range(1, 6 if tag == "unseen" else 5)
            ),
            [],
        )
        (ROOT / (tag + ".jsonl")).write_text(
            "".join(json.dumps(x, separators=(",", ":")) + "\n" for x in rs)
        )


def rows(tag):
    return [json.loads(x) for x in (ROOT / (tag + ".jsonl")).read_text().splitlines()]


def score(raw, labels, path):
    lines = raw.strip().splitlines()
    finals = [
        re.fullmatch(r"FINAL:[ \t]*([A-Za-z]+)\.?[ \t]*", x.strip()) for x in lines
    ]
    found = [x[1] for x in finals if x]
    pick = found[0] if len(found) == 1 and finals[-1] and found[0] in labels else None
    tr = [
        x.removeprefix("Trace:").strip().split(" -> ")
        for x in lines
        if x.startswith("Trace:")
    ]
    seq = tr[0] if len(tr) == 1 else []
    mismatch = next(
        (i for i, label in enumerate(path) if seq[i : i + 1] != [label]),
        len(path) if len(seq) > len(path) else None,
    )
    return dict(
        pick=pick,
        correct=pick == path[-1],
        trace=seq,
        trace_exact=seq == path,
        first_wrong=mismatch,
    )


if __name__ == "__main__":
    main()
