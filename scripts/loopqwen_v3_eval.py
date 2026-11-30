"""M3: evaluate a pinned v3 checkpoint by generation through the ordinary head.

Panels are frozen in ``loopqwen_v3_analysis.py`` before any outcome is read. Records
are appended per generation and skipped on restart, so an interrupted evaluation
resumes without repeating or reordering work. Each record carries the raw generation,
its grade, wall time and exactly how many transitions and interventions ran.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from loopqwen.io import read, save
from loopqwen.v3 import evaluate as ev
from loopqwen.v3 import features, grade
from loopqwen.v3 import module as v3module
from scripts.loopqwen_v3_common import REPORT, RUN, SEED, charged

CORPUS = RUN / "corpus"
TARGET_SLOTS = 4


def load_module(checkpoint):
    from loopqwen.checkpoint import restore

    from loopqwen.io import checkpoint_location

    variant = read(checkpoint_location(checkpoint) / "state.json").get("variant", "base")
    module, _ = v3module.build(SEED, variant)
    state = restore(checkpoint, module)
    module.eval()
    return module, state


class Sink:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done = set()
        if self.path.is_file():
            for line in self.path.read_text().splitlines():
                row = json.loads(line)
                self.done.add((row["cond"], row["id"]))

    def has(self, cond, ident):
        return (cond, ident) in self.done

    def add(self, row):
        with self.path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        self.done.add((row["cond"], row["id"]))


def base_row(item, cond, out, correct, **extra):
    return {
        "cond": cond, "id": item["id"], "family": item["family"], "cohort": item["cohort"],
        "lineage": item["lineage"], "group": item["group"], "pair": item.get("pair"),
        "role": item.get("role"), "correct": bool(correct), "text": out["text"],
        "n_tokens": len(out["tokens"]), "seconds": round(out["seconds"], 4),
        "transitions": out["transitions"], "interventions": out["interventions"], **extra,
    }


def op_kinds(item):
    return [m["kind"] if isinstance(m, dict) else "move" for m in item["instance"]["moves"]]


def kind_of(item):
    return "natural" if item["style"] == "natural" else "exact"


def run_plain(frozen, module, sink, items, conds, guard, fields_for=()):
    """Full-prompt conditions: ``base`` or ``kN`` / ``reset`` (N = module depth)."""
    for n, item in enumerate(items):
        ids = frozen.tokenizer.encode(item["prompt"])
        kind = kind_of(item)
        for cond in conds:
            if sink.has(cond, item["id"]):
                continue
            if cond == "base":
                out = ev.base_generate(frozen, ids, kind)
                extra = {}
            else:
                mode, steps = "normal", item["transitions"]
                if cond.startswith("k"):
                    steps = int(cond[1:])
                elif cond.startswith("reset"):
                    mode, steps = "reset", item["transitions"]
                out = ev.generate(frozen, module, ids, steps, kind, mode=mode,
                                  record_fields=cond in fields_for, family=item["family"])
                extra = {}
                if cond in fields_for:
                    extra["field_ok"] = [
                        ev.field_match(item["family"], r, g)
                        for r, g in zip(out["fields"], item["fields"][:steps])
                    ]
                    extra["field_kinds"] = op_kinds(item)[:steps]
            correct = grade.score(item, out["text"])
            sink.add(base_row(item, cond, out, correct, **extra))
        if n % 20 == 0:
            guard()


def run_carry(frozen, module, sink, items, guard, conds):
    tok = frozen.tokenizer
    for n, item in enumerate(items):
        j, s = item["split"], item["suffix_steps"]
        donor = item["donor"]
        suffix_ids = tok.encode(item["suffix_prompt"])
        kind = "exact"
        if all(sink.has(c, item["id"]) for c in conds):
            continue
        blob, pre = ev.prefix_state(frozen, module, tok.encode(item["prefix_prompt"]), j)
        dblob, dpre = ev.prefix_state(frozen, module, tok.encode(donor["prefix_prompt"]), j)
        own, dnr = module.deserialize(blob), module.deserialize(dblob)
        gold_final, donor_final = item["fields"][-1], donor["fields"][-1]
        infl = ev.slot_influence(module, own, dnr)
        order = list(np.argsort(infl))
        targeted, wrong = set(int(i) for i in order[-TARGET_SLOTS:]), set(int(i) for i in order[:TARGET_SLOTS])
        starts = {
            "restored": (own, "normal"),
            "reset": (own, "reset"),
            "swap": (dnr, "normal"),
            "same_state": (module.deserialize(module.serialize(own)), "normal"),
            "targeted": (ev.patch(own, dnr, targeted), "normal"),
            "wrong_slot": (ev.patch(own, dnr, wrong), "normal"),
            "noise": (ev.noise_like(own, dnr, SEED + n), "normal"),
        }
        pre_ok = ev.field_match(item["family"], pre[-1], item["fields"][j - 1])
        dpre_ok = ev.field_match(item["family"], dpre[-1], donor["state_fields"])
        for cond in conds:
            if sink.has(cond, item["id"]):
                continue
            if cond == "base_suffix":
                out = ev.base_generate(frozen, suffix_ids, kind)
                extra = {}
            else:
                start, mode = starts[cond]
                out = ev.generate(frozen, module, suffix_ids, s, kind, mode=mode, start=start,
                                  record_fields=True, family=item["family"])
                last = out["fields"][-1]
                extra = {
                    "final_field_own": ev.field_match(item["family"], last, gold_final),
                    "final_field_donor": ev.field_match(item["family"], last, donor_final),
                    "slots_replaced": sorted(targeted if cond == "targeted" else wrong if cond == "wrong_slot" else []),
                }
            correct = grade.exact(item["answer"], out["text"])
            follow = grade.exact(donor["answer"], out["text"])
            if cond not in ("base_suffix", "restored", "reset"):
                out["interventions"] += 1          # the boundary state was replaced
            sink.add(base_row(item, cond, out, correct, donor_follow=bool(follow),
                              prefix_field_ok=bool(pre_ok), donor_prefix_field_ok=bool(dpre_ok),
                              suffix_steps=s, **extra))
        if n % 10 == 0:
            guard()


def run_ordinary(frozen, module, sink, guard):
    class Item(dict):
        pass

    for n, (prompt, gold) in enumerate(ev.ORDINARY):
        ident = f"ord{n:02d}"
        ids = frozen.tokenizer.encode(prompt)
        for cond in ("base", "k3"):
            if sink.has(cond, ident):
                continue
            out = (ev.base_generate(frozen, ids, "ordinary") if cond == "base"
                   else ev.generate(frozen, module, ids, 3, "ordinary"))
            sink.add({
                "cond": cond, "id": ident, "family": "ordinary", "cohort": "ordinary",
                "lineage": ident, "group": ident, "pair": None, "role": None,
                "correct": ev.ordinary_correct(gold, out["text"]), "text": out["text"],
                "n_tokens": len(out["tokens"]), "seconds": round(out["seconds"], 4),
                "transitions": out["transitions"], "interventions": out["interventions"],
            })
    guard()


def run_fields(frozen, module, sink, items, guard):
    """Typed readout accuracy per transition on every item, no generation."""
    for n, item in enumerate(items):
        if sink.has("fields", item["id"]):
            continue
        ids = frozen.tokenizer.encode(item["prompt"])
        hidden, _ = ev._prefill(frozen, ids)
        bank = hidden.astype(mx.float32)
        mask = mx.ones(bank.shape[:2], dtype=mx.bool_)
        slots, trail, _ = module.rollout(bank, mask, item["transitions"])
        reads = [ev.readout_fields(module, t) for t in trail[1:]]
        from loopqwen.v3.fit import initial_state
        init_ok = bool(ev.field_match(item["family"], ev.readout_fields(module, trail[0]), initial_state(item)))
        ok = [ev.field_match(item["family"], r, g) for r, g in zip(reads, item["fields"])]
        sink.add({
            "cond": "fields", "id": item["id"], "family": item["family"], "cohort": item["cohort"],
            "lineage": item["lineage"], "group": item["group"], "pair": None, "role": None,
            "correct": bool(ok[-1]), "text": "", "n_tokens": 0, "seconds": 0.0,
            "transitions": item["transitions"], "interventions": 0,
            "field_ok": [bool(v) for v in ok], "init_ok": init_ok,
            "field_kinds": op_kinds(item),
        })
        if n % 40 == 0:
            guard()


def bind(out_dir, args):
    """Bind this tag to checkpoint, corpus and policy; a reused tag cannot mix arms."""
    import hashlib

    from loopqwen.checkpoint import location

    ck = location(args.checkpoint)
    body = {
        "checkpoint": str(args.checkpoint),
        "weights": hashlib.sha256((ck / "adapters.safetensors").read_bytes()).hexdigest(),
        "corpus": {n: hashlib.sha256((CORPUS / f"{n}.json").read_bytes()).hexdigest()
                   for n in ("dev", "locked", "holdout")},
        "policy": ev.POLICY, "panel": args.panel,
    }
    path = out_dir / "binding.json"
    if path.is_file():
        old = read(path)
        if old != body:
            diff = sorted(k for k in body if old.get(k) != body[k])
            raise RuntimeError(f"tag {args.tag} is bound to a different arm; differing: {diff}")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        save(path, body)


def panels(name, args):
    dev, locked, holdout = (read(CORPUS / f"{n}.json") for n in ("dev", "locked", "holdout"))
    by = lambda rows, c: [r for r in rows if r["cohort"] == c]
    if name == "smoke":
        d3 = [r for r in dev if r["cohort"] == "dev" and r["transitions"] == 3]
        return {"depth3": [r for r in d3 if r["family"] == "routing"][:3] + [r for r in d3 if r["family"] == "ledger"][:3],
                "fields": d3[:6], "carry": by(dev, "dev-carry")[:2] + by(dev, "dev-carry")[-2:]}
    if name == "dev":
        d3 = [r for r in dev if r["cohort"] == "dev" and r["transitions"] == 3]
        return {"depth3": d3, "fields": [r for r in dev if r["cohort"] == "dev"],
                "carry": by(dev, "dev-carry")}
    return {
        "depth3": by(locked, "locked-depth3"), "depth6": by(locked, "locked-depth6"),
        "pair": by(locked, "locked-pair"), "natural": by(locked, "locked-natural"),
        "carry": by(locked, "locked-carry"), "fields": by(locked, "locked-depth3") + by(locked, "locked-depth6"),
        "holdout": by(holdout, "holdout")[: args.holdout] if args.holdout else [],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--panel", choices=("smoke", "dev", "locked"), required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--holdout", type=int, default=0)
    parser.add_argument("--skip", default="", help="comma separated panel names to skip")
    args = parser.parse_args()
    skip = set(filter(None, args.skip.split(",")))
    out_dir = REPORT / "eval" / args.tag
    started = time.monotonic()
    with charged("mechanism", f"v3/eval-{args.tag}") as guard:
        frozen = features.Frozen()
        assert mx.default_device() == mx.gpu
        module, state = load_module(args.checkpoint)
        bind(out_dir, args)
        sink = Sink(out_dir / "records.jsonl")
        sets = panels(args.panel, args)
        plan = {
            "depth3": (["base", "k1", "k3", "reset"] if args.panel == "locked" else ["k1", "k3"], ("k3",)),
            "depth6": (["base", "k3", "k6"], ("k6",)),
            "pair": (["base", "k1", "k3"], ()),
            "natural": (["base", "k1", "k3"], ()),
            "holdout": (["base", "k1", "k3"], ()),
        }
        for name, (conds, fields_for) in plan.items():
            if name in sets and name not in skip and sets[name]:
                run_plain(frozen, module, sink, sets[name], conds, guard, fields_for)
        if "fields" in sets and "fields" not in skip:
            run_fields(frozen, module, sink, sets["fields"], guard)
        if "carry" in sets and "carry" not in skip:
            conds = (["base_suffix", "restored", "reset", "swap", "same_state", "targeted", "wrong_slot", "noise"]
                     if args.panel != "dev" else ["restored", "reset", "swap"])
            run_carry(frozen, module, sink, sets["carry"], guard, conds)
        if args.panel == "locked" and "ordinary" not in skip:
            run_ordinary(frozen, module, sink, guard)
        meta = {
            "checkpoint": args.checkpoint, "positions": state.get("positions"),
            "step": state.get("step"), "device": str(mx.default_device()),
            "policy": ev.POLICY, "wall_seconds": round(time.monotonic() - started, 1),
            "peak_memory_gib": round(mx.get_peak_memory() / 2**30, 3),
            "records": len(sink.done),
        }
    save(out_dir / "meta.json", meta)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
