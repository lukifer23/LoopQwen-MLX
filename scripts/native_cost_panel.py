"""Precompute token distances independently of the number of queried live facts."""

import json
import random

from loopqwen.export_runtime import load_export_tokenizer
from loopqwen.io import read
from loopqwen.v3 import features, native
from scripts.native_handoff_panel import ROOT, identity

PANEL = ROOT / "serving.jsonl"


def panel():
    tok = load_export_tokenizer(
        features.BASE,
        eos_token_ids=[
            read(features.BASE / "config.json")["text_config"]["eos_token_id"]
        ],
    )
    for length in (512, 1024, 2048, 4096):
        for n in (3, 12):
            rng = random.Random(f"serving:32141:{n}:{length}")
            world = native.recall_world(rng, n)
            for member in range(2):
                near = world[-1].copy()
                far = world[0].copy()
                if member:
                    for x in (far, near):
                        x["code"] = str(1000 + (int(x["code"]) - 999) % 9000)
                lines = lambda facts: "".join(
                    f"{u['name']}: {u['code']}\n" for u in facts
                )
                head = tok.encode(
                    "Night shift locker codes.\n"
                    + lines([far, *world[1 : n // 2]])
                    + "Retired shelf A: 7416\n"
                )
                tail = tok.encode(
                    "\nRetired shelf B: 3908\n"
                    + lines([*world[max(n // 2, 1) : -1], near])
                    + native.PAD
                    + "\n"
                )
                fill = tok.encode(
                    " The duty clerk completed the routine inspection and filed the shift report."
                )
                need = length - len(head) - len(tail)
                ids = (
                    head + (fill * ((need + len(fill) - 1) // len(fill)))[:need] + tail
                )
                assert len(ids) == length
                cases = [
                    {
                        "name": u["name"],
                        "gold": u["code"],
                        "suffix": tok.encode(native.recall_suffix(u["name"])),
                    }
                    for u in (far, near)
                ]
                row = {
                    "length": length,
                    "n": n,
                    "member": member,
                    "ids": ids,
                    "queries": cases,
                }
                yield dict(id="serving-" + identity(row), **row)


if __name__ == "__main__":
    PANEL.write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in panel())
    )
