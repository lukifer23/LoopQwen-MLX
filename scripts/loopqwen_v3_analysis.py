"""Frozen v3 analysis. Registered before any outcome is read.

Primary intervals: paired bootstrap resampling *source lineages* (10,000 resamples,
seed 31027, 95% percentile). Group-aware robustness: the same statistic resampling
*structural groups* as clusters. Pairs resample the pair id. The headline claim
needs the registered lineage gate; the strongest wording also needs the group-aware
interval to agree. Nothing here changes once an evaluation has started.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from loopqwen.io import save
from loopqwen.v3 import evaluate as ev
from scripts.loopqwen_v3_common import REPORT

REPS = 10_000
SEED = 31027
FAMILIES = ("routing", "ledger")


def load(path):
    rows = defaultdict(dict)
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        rows[r["cond"]][r["id"]] = r
    return rows


def select(rows, cond, cohort, family=None):
    out = [r for r in rows.get(cond, {}).values()
           if r["cohort"] == cohort and (family is None or r["family"] == family)]
    return sorted(out, key=lambda r: r["id"])


def paired(rows, cohort, a, b, family=None, key="correct", unit="lineage"):
    ra, rb = rows.get(a, {}), rows.get(b, {})
    ids = sorted(i for i, r in ra.items()
                 if r["cohort"] == cohort and i in rb and (family is None or r["family"] == family))
    if not ids:
        return None
    va = [float(ra[i][key]) for i in ids]
    vb = [float(rb[i][key]) for i in ids]
    units = [ra[i][unit] if ra[i].get(unit) else i for i in ids]
    out = ev.paired_bootstrap(va, vb, units, REPS, SEED)
    out.update({"a": a, "b": b, "mean_a": float(np.mean(va)), "mean_b": float(np.mean(vb)),
                "unit": unit})
    return out


def rate(rows, cohort, cond, family=None, key="correct"):
    sel = select(rows, cond, cohort, family)
    if not sel:
        return None
    vals = [float(r[key]) for r in sel]
    out = ev.rate(vals, [r["lineage"] for r in sel], REPS, SEED)
    out["groups"] = len({r["group"] for r in sel})
    out["seconds_mean"] = float(np.mean([r["seconds"] for r in sel]))
    out["seconds_median"] = float(np.median([r["seconds"] for r in sel]))
    out["tokens_mean"] = float(np.mean([r["n_tokens"] for r in sel]))
    out["transitions_mean"] = float(np.mean([r["transitions"] for r in sel]))
    return out


def compare(rows, cohort, a, b):
    result = {}
    for family in (*FAMILIES, None):
        name = family or "pooled"
        result[name] = {
            "lineage": paired(rows, cohort, a, b, family),
            "group": paired(rows, cohort, a, b, family, unit="group"),
        }
    return result


def pair_rates(rows, cond):
    by = defaultdict(list)
    for r in rows.get(cond, {}).values():
        if r["cohort"] == "locked-pair":
            by[r["pair"]].append(r)
    both = {p: float(all(x["correct"] for x in v) and len(v) == 2) for p, v in by.items()}
    return both, {p: v[0]["group"] for p, v in by.items()}


def pair_summary(rows):
    out = {}
    for cond in ("base", "k1", "k3"):
        both, _ = pair_rates(rows, cond)
        if both:
            out[cond] = {"complete_pair_rate": float(np.mean(list(both.values()))), "pairs": len(both)}
    k3, groups = pair_rates(rows, "k3")
    k1, _ = pair_rates(rows, "k1")
    ids = sorted(set(k3) & set(k1))
    if ids:
        out["k3_minus_k1"] = ev.paired_bootstrap([k3[i] for i in ids], [k1[i] for i in ids], ids, REPS, SEED)
        out["k3_minus_k1_group"] = ev.paired_bootstrap(
            [k3[i] for i in ids], [k1[i] for i in ids], [groups[i] for i in ids], REPS, SEED)
    return out


def field_table(rows, cohort):
    sel = select(rows, "fields", cohort)
    table = defaultdict(list)
    kinds = defaultdict(list)
    for r in sel:
        for step, (ok, kind) in enumerate(zip(r["field_ok"], r["field_kinds"]), start=1):
            table[f"{r['family']}/step{step}of{r['transitions']}"].append(ok)
            kinds[f"{r['family']}/{kind or 'move'}"].append(ok)
    init = defaultdict(list)
    for r in sel:
        if "init_ok" in r:
            init[r["family"]].append(r["init_ok"])
    return {
        "initial_state": {k: {"acc": float(np.mean(v)), "n": len(v)} for k, v in sorted(init.items())},
        "by_step": {k: {"acc": float(np.mean(v)), "n": len(v)} for k, v in sorted(table.items())},
        "by_operation": {k: {"acc": float(np.mean(v)), "n": len(v)} for k, v in sorted(kinds.items())},
    }


def carry_summary(rows):
    out = {"cond": {}}
    conds = ["base_suffix", "restored", "reset", "swap", "same_state", "targeted", "wrong_slot", "noise"]
    for cond in conds:
        sel = select(rows, cond, "locked-carry") or select(rows, cond, "dev-carry")
        if not sel:
            continue
        cohort = sel[0]["cohort"]
        out["cohort"] = cohort
        out["cond"][cond] = {
            "own_answer": rate(rows, cohort, cond),
            "donor_follow": rate(rows, cohort, cond, key="donor_follow"),
            "by_family": {f: rate(rows, cohort, cond, f) for f in FAMILIES},
            "transitions_mean": float(np.mean([r["transitions"] for r in sel])),
            "interventions_mean": float(np.mean([r["interventions"] for r in sel])),
        }
    cohort = out.get("cohort")
    if cohort:
        out["restored_vs_reset"] = compare(rows, cohort, "restored", "reset")
        out["restored_vs_base_suffix"] = compare(rows, cohort, "restored", "base_suffix")
        out["swap_follow"] = {}
        for control in ("same_state", "wrong_slot", "noise", "reset"):
            for unit in ("lineage", "group"):
                out["swap_follow"][f"targeted_vs_{control}/{unit}"] = paired(
                    rows, cohort, "targeted", control, key="donor_follow", unit=unit)
        for control in ("same_state", "wrong_slot", "noise"):
            out["swap_follow"][f"swap_vs_{control}/lineage"] = paired(
                rows, cohort, "swap", control, key="donor_follow")
        pre = select(rows, "restored", cohort)
        out["prefix_state_field_accuracy"] = {
            "own": float(np.mean([r["prefix_field_ok"] for r in pre])),
            "donor": float(np.mean([r["donor_prefix_field_ok"] for r in pre])),
        }
        out["suffix_final_field_follows_donor_under_swap"] = float(np.mean(
            [r.get("final_field_donor", False) for r in select(rows, "swap", cohort)] or [0]))
        out["suffix_final_field_own_under_restore"] = float(np.mean(
            [r.get("final_field_own", False) for r in pre] or [0]))
    return out


def summarize(rows):
    s = {"panels": {}}
    for cohort, conds in (
        ("locked-depth3", ("base", "k1", "k3", "reset")), ("locked-depth6", ("base", "k3", "k6")),
        ("locked-natural", ("base", "k1", "k3")), ("holdout", ("base", "k1", "k3")),
        ("dev", ("k1", "k3", "reset")),
    ):
        p = {}
        for cond in conds:
            if rows.get(cond) and select(rows, cond, cohort):
                p[cond] = {"pooled": rate(rows, cohort, cond),
                           **{f: rate(rows, cohort, cond, f) for f in FAMILIES}}
        if p:
            s["panels"][cohort] = p
    cmp = {}
    for cohort, pairs in (
        ("locked-depth3", (("k3", "k1"), ("k3", "reset"), ("k3", "base"))),
        ("locked-depth6", (("k6", "k3"), ("k6", "base"))),
        ("locked-natural", (("k3", "k1"), ("k3", "base"))),
        ("holdout", (("k3", "k1"), ("k3", "base"))),
        ("dev", (("k3", "k1"), ("k3", "reset"))),
    ):
        for a, b in pairs:
            if select(rows, a, cohort) and select(rows, b, cohort):
                cmp[f"{cohort}:{a}-{b}"] = compare(rows, cohort, a, b)
    s["comparisons"] = cmp
    s["pairs"] = pair_summary(rows)
    s["fields"] = {c: field_table(rows, c) for c in ("locked-depth3", "locked-depth6", "dev")
                   if select(rows, "fields", c)}
    s["carry"] = carry_summary(rows)
    ordc = {c: float(np.mean([r["correct"] for r in rows[c].values() if r["cohort"] == "ordinary"]))
            for c in ("base", "k3") if any(r["cohort"] == "ordinary" for r in rows.get(c, {}).values())}
    s["ordinary"] = ordc
    return s


def gates(s):
    g = {}
    P = s["panels"]
    C = s["comparisons"]

    def lo(name, fam):
        return C[name][fam]["lineage"]["lo"]

    def diff(name, fam):
        return C[name][fam]["lineage"]["diff"]

    if "locked-depth3" in P and "locked-depth3:k3-k1" in C:
        n = "locked-depth3:k3-k1"
        g["1_depth3"] = bool(
            P["locked-depth3"]["k3"]["pooled"]["rate"] >= 0.70
            and diff(n, "routing") >= 0.10 and diff(n, "ledger") >= 0.10 and lo(n, "pooled") > 0)
        g["1_depth3_group_aware"] = bool(g["1_depth3"] and C[n]["pooled"]["group"]["lo"] > 0)
    if "locked-depth6" in P and "locked-depth6:k6-k3" in C:
        n = "locked-depth6:k6-k3"
        g["2_depth6"] = bool(
            P["locked-depth6"]["k6"]["pooled"]["rate"] >= 0.50 and diff(n, "pooled") >= 0.10
            and lo(n, "pooled") > 0 and diff(n, "routing") > 0 and diff(n, "ledger") > 0)
        g["2_depth6_group_aware"] = bool(g["2_depth6"] and C[n]["pooled"]["group"]["lo"] > 0)
    pr = s.get("pairs", {})
    if "k3" in pr and "k3_minus_k1" in pr:
        g["3_pairs"] = bool(pr["k3"]["complete_pair_rate"] >= 0.25 and pr["k3_minus_k1"]["diff"] > 0)
    if "locked-depth3:k3-reset" in C:
        g["4_reset"] = bool(lo("locked-depth3:k3-reset", "pooled") > 0)
    cs = s.get("carry", {})
    if cs.get("swap_follow"):
        need = [cs["swap_follow"][f"targeted_vs_{c}/lineage"] for c in ("same_state", "wrong_slot", "noise")]
        g["5_swap"] = bool(all(x and x["lo"] > 0 for x in need))
    if cs.get("restored_vs_reset"):
        r = cs["restored_vs_reset"]["pooled"]["lineage"]
        a = cs["cond"]["restored"]["own_answer"]["rate"]
        g["6_carry_beats_reset"] = bool(r["lo"] > 0)
        g["6_carry_state_sufficiency"] = bool(r["lo"] > 0 and a >= 0.60)
    if "locked-natural:k3-k1" in C:
        n = "locked-natural:k3-k1"
        ok = lo(n, "pooled") > 0 and diff(n, "routing") > 0 and diff(n, "ledger") > 0
        o = s.get("ordinary", {})
        keep = (o.get("base", 0) - o.get("k3", 0)) <= 0.05 if o else None
        g["7_natural"] = bool(ok and keep) if keep is not None else None
    required = [g.get(k) for k in ("1_depth3", "2_depth6", "3_pairs", "4_reset", "5_swap", "7_natural")]
    g["promotion"] = bool(all(v is True for v in required))
    return g


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    d = REPORT / "eval" / args.tag
    s = summarize(load(d / "records.jsonl"))
    s["gates"] = gates(s)
    save(d / "analysis.json", s)
    print(json.dumps({"gates": s["gates"], "panels": {
        c: {k: {f: round(v["rate"], 3) for f, v in cond.items() if v} for k, cond in p.items()}
        for c, p in s["panels"].items()}}, indent=1))


if __name__ == "__main__":
    main()
