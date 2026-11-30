"""A4.2: fact accessibility of frozen Qwen banks. Writes raw per-row predictions."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from loopqwen.io import save
from loopqwen.v3 import diagset, features, probe
from loopqwen.v3 import evaluate as ev
from scripts.loopqwen_v3_common import REPORT, charged

OUT = REPORT / "diag" / "probe"
TRAIN_STYLES = ("work_order", "compact")


def is_fit_row(r):
    return diagset.split_of(r["group"]) == "train" and r["style"] in TRAIN_STYLES


def is_test_row(r):
    return diagset.split_of(r["group"]) == "test"


def stats_for(items, tap):
    col = {"mid": 2, "final": 3}[tap]
    n, s, s2 = 0, 0.0, 0.0
    for it in items:
        x = it[col].astype(np.float32)
        n += len(x)
        s = s + x.sum(0)
        s2 = s2 + (x * x).sum(0)
    mu = s / n
    return mu, np.sqrt(np.maximum(s2 / n - mu * mu, 1e-6))


def run_family(family, rows, feats, steps, seed):
    fields = probe.FIELDS[family]
    idx = [i for i, r in enumerate(rows) if r["family"] == family]
    fit = [i for i in idx if is_fit_row(rows[i])]
    test = [i for i in idx if is_test_row(rows[i])]
    plan = [("final", "blind", False), ("final", "aligned", False), ("mid", "blind", False),
            ("mid", "aligned", False), ("literal", "literal-blind", False),
            ("literal", "literal-aligned", False), ("final", "blind", True), ("final", "aligned", True)]
    preds = {}
    packs = {}
    for ptap in ("final", "mid"):
        stats = stats_for([feats[i] for i in fit], ptap)
        gp = {}
        for name, sel in (("train", fit), ("test", test)):
            gp[name] = {"rows": [rows[i] for i in sel],
                        "gpu": tuple(mx.array(a) for a in probe.pack([feats[i] for i in sel], fields, ptap))}
        packs[ptap] = (gp, stats)
    for tap, mode, shuffled in plan:
        ptap = "final" if tap == "literal" else tap
        gp, stats = packs[ptap]
        t0 = time.monotonic()
        tr, te = probe.fit_readout(mode, ptap, gp["train"], gp["test"], fields, family, seed=seed, steps=steps,
                                   shuffle=shuffled, stats=None if tap == "literal" else stats)
        name = f"{tap}/{mode}" + ("/shuffle" if shuffled else "")
        preds[name] = {"train": tr, "test": te, "seconds": round(time.monotonic() - t0, 1)}
    maj = {f: int(np.bincount([probe.label_of(rows[i], f) for i in fit]).argmax()) for f in fields}
    preds["majority"] = {"train": {f: np.full(len(fit), maj[f]) for f in fields},
                         "test": {f: np.full(len(test), maj[f]) for f in fields}, "seconds": 0}
    return fit, test, fields, preds


def summarise(rows, fit, test, fields, preds):
    out = {}
    groups = [rows[i]["group"] for i in test]
    for name, p in preds.items():
        per_field, row_ok = {}, np.ones(len(test), bool)
        for f in fields:
            ok = np.array([int(p["test"][f][k]) == probe.label_of(rows[i], f) for k, i in enumerate(test)])
            per_field[f] = float(ok.mean())
            row_ok &= ok
        mean_field = np.mean([np.array([int(p["test"][f][k]) == probe.label_of(rows[i], f) for k, i in enumerate(test)])
                              for f in fields], axis=0)
        train_ok = np.mean([np.mean([int(p["train"][f][k]) == probe.label_of(rows[i], f) for k, i in enumerate(fit)])
                            for f in fields])
        ci = ev.paired_bootstrap(mean_field, np.zeros_like(mean_field), groups, 2000, 31027)
        pair_ok = {}
        for k, i in enumerate(test):
            pair_ok.setdefault((rows[i]["pair"], rows[i]["style"], rows[i]["variant"]), []).append(row_ok[k])
        complete = [all(v) and len(v) == 2 for v in pair_ok.values()]
        by_wording = {w: float(np.mean([mean_field[k] for k, i in enumerate(test) if (rows[i]["style"] == "chatty") == (w == "held")]))
                      for w in ("in", "held")}
        entry = {"mean_field": float(mean_field.mean()), "ci": [ci["lo"], ci["hi"]], "per_field": per_field,
                 "full_vector": float(row_ok.mean()), "train_mean_field": float(train_ok),
                 "complete_pairs": float(np.mean(complete)) if complete else None,
                 "by_wording": by_wording, "groups": len(set(groups)), "n": len(test), "seconds": p["seconds"]}
        if "stock0" in fields:
            tot_ok, mae = [], []
            for k, i in enumerate(test):
                gold = sum(rows[i]["facts"][f"stock{j}"] * rows[i]["facts"][f"price{j}"] for j in range(3))
                pred = sum(int(p["test"][f"stock{j}"][k]) * int(p["test"][f"price{j}"][k]) for j in range(3))
                tot_ok.append(pred == gold); mae.append(abs(pred - gold))
            entry["initial_total_from_extracted"] = {"exact": float(np.mean(tot_ok)), "mae": float(np.mean(mae))}
        out[name] = entry
    return out


def contrast(rows, test, fields, preds, a, b):
    groups = [rows[i]["group"] for i in test]
    def mean_field(name):
        return np.mean([np.array([int(preds[name]["test"][f][k]) == probe.label_of(rows[i], f)
                                  for k, i in enumerate(test)]) for f in fields], axis=0)
    return ev.paired_bootstrap(mean_field(a), mean_field(b), groups, 2000, 31027)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-family", type=int, default=160)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", default="d1-probe")
    parser.add_argument("--tag", default="d1")
    args = parser.parse_args()
    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    with charged("mechanism", f"v3/diag-probe-{args.tag}") as guard:
        frozen = features.Frozen()
        assert mx.default_device() == mx.gpu
        rows = diagset.build_probe(args.per_family, seed=args.seed)
        guard()
        t0 = time.monotonic()
        receipt = {"device": frozen.device, "rows": len(rows),
                   "tokenizer": features.network_identity(frozen)["tokenizer_digest"],
                   "layer": probe.LAYER, "steps": args.steps, "seed": args.seed}
        summary, cases = {}, []
        for family in ("routing", "ledger"):
            fam_rows = [r for r in rows if r["family"] == family]
            feats, parity = probe.extract(frozen, fam_rows)
            receipt.setdefault("parity", {})[family] = parity
            guard()
            fit, test, fields, preds = run_family(family, fam_rows, feats, args.steps, 0)
            rows_f = fam_rows
            del feats
            guard()
            summary[family] = summarise(rows_f, fit, test, fields, preds)
            summary[family]["contrasts"] = {
                "mid_blind_minus_final_blind": contrast(rows_f, test, fields, preds, "mid/blind", "final/blind"),
                "mid_aligned_minus_final_aligned": contrast(rows_f, test, fields, preds, "mid/aligned", "final/aligned"),
                "final_blind_minus_shuffle": contrast(rows_f, test, fields, preds, "final/blind", "final/blind/shuffle"),
                "final_aligned_minus_shuffle": contrast(rows_f, test, fields, preds, "final/aligned", "final/aligned/shuffle"),
            }
            for name, p in preds.items():
                for k, i in enumerate(test):
                    cases.append({"cond": name, "family": family, "group": rows_f[i]["group"], "pair": rows_f[i]["pair"],
                                  "style": rows_f[i]["style"], "variant": rows_f[i]["variant"], "role": rows_f[i]["role"],
                                  "gold": {f: probe.label_of(rows_f[i], f) for f in fields},
                                  "pred": {f: int(p["test"][f][k]) for f in fields}})
        receipt["summary"] = summary
        receipt["wall_seconds"] = round(time.monotonic() - t0, 1)
        receipt["peak_memory_gib"] = round(mx.get_peak_memory() / 2**30, 3)
    save(out / "summary.json", receipt)
    with (out / "cases.jsonl").open("w") as handle:
        for c in cases:
            handle.write(json.dumps(c) + "\n")
    for fam, s in summary.items():
        print(fam)
        for name, e in s.items():
            if name != "contrasts":
                print(f"  {name:28s} test {e['mean_field']:.3f} train {e['train_mean_field']:.3f} full {e['full_vector']:.3f} held-wording {e['by_wording']['held']:.3f}")
        for k, v in s["contrasts"].items():
            print(f"  {k}: {v['diff']:+.3f} [{v['lo']:+.3f},{v['hi']:+.3f}]")


if __name__ == "__main__":
    main()
