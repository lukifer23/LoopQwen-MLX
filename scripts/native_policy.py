"""Full-history comprehension gate for one persistent rule applied to an unseen event."""

import argparse
import itertools
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from loopqwen.io import digest, read, save
from loopqwen.v3 import features, native
from scripts.middle_depth_budget import worker
from scripts.native_handoff import generate
from scripts.native_handoff_panel import ROOT, identity

PANEL = ROOT / "policy.jsonl"
OUT = Path("docs/measurements/native-policy")
FORMS = (
    "If the seal is {mark}, HOLD the crate. Otherwise RELEASE it.",
    "RELEASE the crate unless its seal is {mark}. If it is {mark}, HOLD it.",
)


def reference(actions, event):
    active = None
    for verb, mark in actions:
        active = mark if verb == "set" else None
    return "HOLD" if active == event else "RELEASE"


def reference_table(actions, event):
    decisions = {"blue": "RELEASE", "red": "RELEASE"}
    for verb, mark in actions:
        decisions = dict.fromkeys(decisions, "RELEASE")
        if verb == "set":
            decisions[mark] = "HOLD"
    return decisions[event]


def panel():
    for split in ("development", "confirmation"):
        rng = random.Random("native-policy/20261202/" + split)
        for i in range(8 if split == "development" else 16):
            crate = f"crate {rng.randrange(100000, 999999)}"
            colors = ["blue", "red"]
            rng.shuffle(colors)
            world = []
            for state, event, history in itertools.product(range(2), repeat=3):
                acts = [("set", colors[state])]
                if history:
                    acts = [("set", colors[1 - state]), ("revoke", None)] + acts
                text = [f"Night shift instructions for {crate}."]
                for verb, mark in acts:
                    text.append(
                        "Cancel the previous seal instruction."
                        if verb == "revoke"
                        else FORMS[i % 2].format(mark=mark)
                    )
                text.append("Inventory: one crate. Shift complete.\n")
                suffix = f"Day shift inspects {crate}. Its seal is {colors[event]}. What must day shift do? Answer with HOLD or RELEASE.\nAnswer:"
                gold = reference(acts, colors[event])
                assert gold == reference_table(acts, colors[event])
                world.append(
                    {
                        "prefix": "\n".join(text),
                        "suffix": suffix,
                        "state": state,
                        "event": event,
                        "history": history,
                        "gold": gold,
                    }
                )
            yield {
                "id": split + "-" + identity(world),
                "split": split,
                "group": i,
                "wording": i % 2,
                "cases": world,
            }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["freeze", "development", "confirmation"])
    args = ap.parse_args()
    if args.action == "freeze":
        PANEL.write_text(
            "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in panel())
        )
        return
    if (
        args.action == "confirmation"
        and not read(OUT / "development.json")["base_pass"]
    ):
        raise ValueError("full-history comprehension prerequisite failed")
    if (
        digest(PANEL)
        != "829a557fe9d6616ba1d42d3bea61fc46c06fb01c0c7574c97e8c3bcc85e3a955"
    ):
        raise ValueError("policy manifest identity")
    records = []
    controls = {}
    items = [
        json.loads(s)
        for s in PANEL.read_text().splitlines()
        if json.loads(s)["split"] == args.action
    ]
    with worker(
        "qualify", "policy-" + args.action, root=OUT, budgets={"qualify": 480}
    ) as guard:
        net = native.Native(features.Frozen())
        for group in items:
            for case in group["cases"]:
                cache = net.new_cache()
                lg = net.feed(net.ids(case["prefix"]) + net.ids(case["suffix"]), cache)
                out = generate(net, cache, lg)
                answer = re.fullmatch(r"[ \t]*(HOLD|RELEASE)[ \t]*", out["text"])
                records.append(
                    {
                        "group": group["id"],
                        "state": case["state"],
                        "event": case["event"],
                        "history": case["history"],
                        "wording": group["wording"],
                        "gold": case["gold"],
                        "text": out["text"],
                        "token_ids": out["token_ids"],
                        "stop": out["stop"],
                        "correct": bool(answer and answer.group(1) == case["gold"]),
                    }
                )
                for label, text in (
                    (
                        "history",
                        case["prefix"]
                        + "What must day shift do? Answer with HOLD or RELEASE.\nAnswer:",
                    ),
                    ("suffix", case["suffix"]),
                ):
                    key = label + "-" + identity(text)
                    if key not in controls:
                        c = net.new_cache()
                        controls[key] = generate(net, c, net.feed(net.ids(text), c))
                    records[-1][label + "_correct"] = (
                        controls[key]["text"].strip(" \t") == case["gold"]
                    )
                    records[-1][label + "_key"] = key
                # A literal overlap rule sees both color mentions after an override.
                event = re.search(r"Its seal is (\w+)", case["suffix"])[1]
                records[-1]["lexical_correct"] = (
                    "HOLD" if event in case["prefix"] else "RELEASE"
                ) == case["gold"]
                guard()
        pairs = defaultdict(list)
        for r in records:
            pairs[r["group"], r["event"], r["history"]].append(r["correct"])
        both = sum(all(v) for v in pairs.values())
        assert all(len(v) == 2 for v in pairs.values())
        save(
            OUT / f"{args.action}.json",
            {
                "panel": digest(PANEL),
                "correct": sum(r["correct"] for r in records),
                "members": len(records),
                "both": both,
                "pairs": len(pairs),
                "base_pass": both / len(pairs) >= 0.60,
                "records": records,
                "controls": controls,
            },
        )


if __name__ == "__main__":
    main()
