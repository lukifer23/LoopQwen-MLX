"""Lineage m1: hidden-history memory. Stages: ``fixture``, ``build`` (freeze), ``fit``, ``eval``."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from loopqwen.io import save
from loopqwen.v3 import corpus, memory as M, worlds
from scripts.loopqwen_v3_common import REPORT, RUN

OUT = REPORT / "memory"
DATA = RUN / "memory"
SEED = "m1"
TARGETS = {"hp3": 150, "hp6": 200, "vis": 100, "noeffect": 100, "unseen": 100, "relabel": 100, "six": 300}
DEV = {"hp3": 100, "hp6": 100}


def fixture():
    def inst(pct, extra=()):
        return {"family": "ledger", "template": "discount", "query": 0,
                "items": [{"name": "bolt", "stock": 1, "price": 2}, {"name": "crate", "stock": 0, "price": 3},
                          {"name": "nut", "stock": 0, "price": 2}],
                "moves": [{"kind": "total_discount", "value": pct}, *extra]}
    out = {}
    for pct in (10, 20):
        pre, full = inst(pct), inst(pct, [{"kind": "receive", "item": 0, "value": 2}])
        rows = {}
        for name, ref in (("execute", worlds.execute), ("execute_alt", worlds.execute_alt)):
            rows[name] = {"prefix_state": ref(pre)["states"][-1], "final": ref(full)["endpoint"]}
        out[f"discount_{pct}"] = rows
    same = all(out["discount_10"][r]["prefix_state"] == out["discount_20"][r]["prefix_state"] for r in ("execute", "execute_alt"))
    diff = out["discount_10"]["execute"]["final"]["total"], out["discount_20"]["execute"]["final"]["total"]
    out["visible_state_identical"], out["answers"] = same, list(diff)
    out["references_agree"] = all(out[f"discount_{p}"]["execute"] == out[f"discount_{p}"]["execute_alt"] for p in (10, 20))
    return out


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build(args):
    t0 = time.monotonic()
    fx = fixture()
    assert fx["visible_state_identical"] and fx["references_agree"] and fx["answers"] == [5, 4], fx
    panels, stats = {}, {}
    # depth-3 panels are drawn from all groups, then dev/test are split by group; training excludes them
    for name, depth, split, unseen in (("hp3", 3, (1, 2), False), ("vis", 3, (1, 2), False),
                                       ("noeffect", 3, (1, 2), False), ("unseen", 3, (1, 2), True)):
        want = 900 if name == "hp3" else TARGETS[name] + (DEV.get(name, 0))
        pairs, counts = M.build_pairs(name, want, SEED, depth, split, allow_unseen=unseen, bucket=(0, 100))
        panels[name], stats[name] = pairs, counts
    p6, c6 = M.build_pairs("hp6", TARGETS["hp6"], SEED, 6, 3, bucket=(82, 100))
    d6, _ = M.build_pairs("hp6", DEV["hp6"], SEED + "-dev", 6, 3, bucket=(70, 82))
    panels["hp6"], stats["hp6"] = p6, c6
    panels["dev_hp6_raw"] = d6
    by_dev = lambda p: corpus.bucket(p["group"]) % 2 == 0
    dev_rows = {}
    for name in ("hp3", "hp6"):
        pairs = panels[name]
        if name == "hp3":
            dev = [p for p in pairs if by_dev(p)][:DEV[name]]
            test = [p for p in pairs if not by_dev(p)][:TARGETS[name]]
        else:
            dev, test = panels["dev_hp6_raw"][:DEV[name]], pairs[:TARGETS[name]]
        dev_rows[name], panels[name] = dev, test
    # relabelling slice: hp3 test pairs with the item lines permuted (same pair, new entity order)
    rng = random.Random(f"{SEED}:relabel")
    relabel = []
    for p in panels["hp3"]:
        perm = [1, 2, 0] if rng.random() < 0.5 else [2, 0, 1]
        a, b = M.permute_items(p["a"], perm), M.permute_items(p["b"], perm)
        if a and b and p["j"]:
            q = dict(p, panel="relabel", a=a, b=b, pair=worlds.stable({"relabel": p["pair"], "perm": perm})[:14])
            if M.visible(a["states"][p["j"] - 1]) == M.visible(b["states"][p["j"] - 1]) and M.answer_of(a, p["query"]) != M.answer_of(b, p["query"]):
                relabel.append(q)
    panels["relabel"] = relabel[: TARGETS["relabel"]]
    panels.pop("dev_hp6_raw")
    rows, failures = M.freeze(panels)
    drows, dfail = M.freeze({f"dev_{k}": v for k, v in dev_rows.items()})
    # six-operation single cases (complete-state bar), held-out groups
    six = []
    for c in M.stream_cases(f"{SEED}:six", 6):
        if corpus.bucket(M.group_of(c)) >= 82:
            six.append({"case": c, "group": M.group_of(c)})
        if len(six) >= TARGETS["six"]:
            break
    test_groups = {r["group"] for r in rows} | {M.group_of(x["case"]) for x in six}
    held_groups = {M.group_of(p[k]) for v in list(panels.values()) + list(dev_rows.values()) for p in v for k in ("a", "b")}
    held_groups |= {M.group_of(x["case"]) for x in six}
    train_spec = {"seed": f"{SEED}:train", "depths": [1, 2, 3], "templates": ["discount", "flat", "transfer"],
                  "excluded_groups": sorted(held_groups), "primitives": {"discount": list(worlds.DISCOUNT_PCTS), "fee": list(worlds.FEE_PCTS)},
                  "unseen_primitive_value": 15}
    frozen = {"fixture": fx, "targets": TARGETS, "achieved": {k: len(v) for k, v in panels.items()} | {"six": len(six)},
              "edit_balance": stats, "dev": {k: len(v) for k, v in dev_rows.items()},
              "failures": failures + dfail, "pairs": rows, "dev_pairs": drows,
              "six": [{"id": worlds.stable(x["case"]["instance"])[:14], "group": x["group"], "instance": x["case"]["instance"],
                       "states": x["case"]["states"], "endpoint": x["case"]["endpoint"]} for x in six],
              "train_spec": train_spec}
    frozen["digest"] = digest({k: v for k, v in frozen.items() if k != "digest"})
    assert not frozen["failures"], frozen["failures"][:3]
    assert all(r["visible_equal"] for r in rows if r["panel"] in ("hp3", "hp6", "unseen", "relabel", "noeffect"))
    assert not any(r["visible_equal"] for r in rows if r["panel"] == "vis")
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    save(DATA / "panel.json", frozen)
    summary = {k: frozen[k] for k in ("fixture", "targets", "achieved", "edit_balance", "dev", "digest")}
    summary["groups"] = {n: len({r["group"] for r in rows if r["panel"] == n}) for n in panels}
    summary["train_groups_excluded"] = len(held_groups)
    summary["seconds"] = round(time.monotonic() - t0, 1)
    save(OUT / "panel-summary.json", summary)
    print(json.dumps(summary, indent=1))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    args = parser.parse_args()
    {"build": build}[args.cmd](args)


if __name__ == "__main__":
    main()
