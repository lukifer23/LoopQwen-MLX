"""Evaluate the locked v2.1 repair on fresh cohorts.

The child is loaded by digest only. Parent and child are scored on the same frozen
items, and the child is additionally scored at several depths on identical weights,
so the repair effect and the recurrence effect are separated. The registered
mechanism bars are applied unchanged.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import mlx.core as mx

from loopqwen.io import digest, save, read
from loopqwen.store import Store, load_config
from loopqwen.v21_eval import paired_bootstrap
from loopqwen.v21_grading import check_pairs
from scripts.loopqwen_v21_common import REPORT, charged
from scripts.loopqwen_v21_repair_diagnose import (
    load_gz,
    load_model,
    probe,
    run_intervention,
)
from scripts.loopqwen_v21_worlds import save_gz

DATA = Path("research/sources/loopqwen-v21/repair")
OUT = REPORT / "repair"
CACHE = Path("outputs/repair-eval-cache")
PARENT = "921e4d491c1f6f0d12e2100ee46f25fc38370e922364317cef7051a743750176"
FAMILIES = ("routing", "ledger", "power")
DONATIONS = ("last_token", "tail_span", "common_span", "full", "pre_recurrent")
GATES = {
    "k3_absolute": 0.70,
    "k3_minus_k1": 0.10,
    "k6_absolute": 0.50,
}


def block(rows, family=None):
    subset = [row for row in rows if family is None or row["family"] == family]
    return {
        "correct": sum(row["correct"] for row in subset),
        "complete": sum(row["complete"] for row in subset),
        "total": len(subset),
    }


def families(rows):
    return {family: block(rows, family) for family in FAMILIES}


def lineage_pairs(left, right, family=None, transitions=None):
    """Per-lineage success differences, the unit the registered intervals resample."""
    left_map = {row["case_id"]: row for row in left}
    right_map = {row["case_id"]: row for row in right}
    groups = {}
    for case, row in left_map.items():
        other = right_map[case]
        if family is not None and row["family"] != family:
            continue
        if transitions is not None and row["transitions"] != transitions:
            continue
        entry = groups.setdefault((row["family"], row["lineage"]), [0, 0, 0])
        entry[0] += int(row["correct"])
        entry[1] += int(other["correct"])
        entry[2] += 1
    return [entry[0] / entry[2] - entry[1] / entry[2] for entry in groups.values()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", help="Child manifest; defaults to pins/repair-child")
    parser.add_argument("--cap", type=float, default=2700.0)
    parser.add_argument(
        "--lean",
        action="store_true",
        help="Skip parent K1 and natural probe K1; no registered bar uses them",
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with charged("mechanism", "mechanism/eval-repair") as guard:
        config = load_config()
        store = Store(config["root"], config)
        if args.generation:
            child_manifest = args.generation
        else:
            ref = store.get_ref("pins/repair-child")
            if not ref:
                raise SystemExit("No pins/repair-child; pass --generation")
            child_manifest = ref["manifest"]
        store.close()
        started = time.monotonic()

        eval3 = load_gz(DATA / "repair-eval-3.json.gz")
        eval6 = load_gz(DATA / "repair-eval-6.json.gz")
        natural = load_gz(DATA / "repair-natural.json.gz")
        pairs = load_gz(DATA / "repair-pairs.json.gz")

        parent, ptok, _pdir, pstate = load_model(PARENT)
        guard(force=True)
        child, ctok, cdir, cstate = load_model(child_manifest, readout=False)
        guard(force=True)

        results = {}
        CACHE.mkdir(parents=True, exist_ok=True)
        restored = []

        def run(name, model, tok, rows, passes, free=False):
            """Each phase is cached, so an interrupted evaluation resumes, not restarts."""
            path = CACHE / f"{name}-{child_manifest[:8]}.json.gz"
            if path.is_file():
                restored.append(name)
                return load_gz(path)
            trace = probe(model, tok, rows, passes, free=free)
            guard(force=True)
            save_gz(path, trace)
            return trace

        # Gate-critical phases first: an interruption cannot cost the primary bars.
        results["child_3k1"] = run("child_3k1", child, ctok, eval3, 1)
        results["child_3k3"] = run("child_3k3", child, ctok, eval3, 3)
        results["child_6k3"] = run("child_6k3", child, ctok, eval6, 3)
        results["child_6k6"] = run("child_6k6", child, ctok, eval6, 6)
        results["parent_3k3"] = run("parent_3k3", parent, ptok, eval3, 3)
        probe_depths = (3,) if args.lean else (1, 3)
        for passes in probe_depths:
            results[f"natural_parent_probe_{passes}"] = run(
                f"natural_parent_probe_{passes}", parent, ptok, natural, passes
            )
            results[f"natural_child_probe_{passes}"] = run(
                f"natural_child_probe_{passes}", child, ctok, natural, passes
            )
        results["natural_parent_free_3"] = run(
            "natural_parent_free_3", parent, ptok, natural, 3, free=True
        )
        results["natural_child_free_3"] = run(
            "natural_child_free_3", child, ctok, natural, 3, free=True
        )
        eval_pairs = load_gz(DATA / "repair-eval-pairs.json.gz")
        results["pairs_parent"] = run("pairs_parent", parent, ptok, eval_pairs, 3)
        results["pairs_child"] = run("pairs_child", child, ctok, eval_pairs, 3)

        intervention_path = CACHE / f"interventions-{child_manifest[:8]}.json.gz"
        if intervention_path.is_file():
            intervention_rows = load_gz(intervention_path)
            restored.append("interventions")
        else:
            intervention_rows = []
            for index, pair in enumerate(pairs):
                intervention_rows.append(run_intervention(child, ctok, pair, index))
                guard(force=True)
                if time.monotonic() - started > args.cap:
                    break
            save_gz(intervention_path, intervention_rows)

        pairing = {
            "parent_child_3": check_pairs(results["parent_3k3"], results["child_3k3"], "parent-child 3T"),
            "child_3_depths": check_pairs(results["child_3k1"], results["child_3k3"], "child 3T K1-K3"),
            "child_6_depths": check_pairs(results["child_6k3"], results["child_6k6"], "child 6T K3-K6"),
            "eval_pairs": check_pairs(results["pairs_parent"], results["pairs_child"], "one-fact pairs"),
        }

        k3 = results["child_3k3"]
        k1 = results["child_3k1"]
        k6 = results["child_6k6"]
        k6_k3 = results["child_6k3"]

        family_effects = {
            family: paired_bootstrap(
                lineage_pairs(k3, k1, family=family, transitions=3)
            )
            for family in FAMILIES
        }
        pooled = paired_bootstrap(lineage_pairs(k3, k1, transitions=3))
        six = paired_bootstrap(lineage_pairs(k6, k6_k3, transitions=6))
        repair = paired_bootstrap(lineage_pairs(k3, results["parent_3k3"], transitions=3))
        repair_families = {
            family: paired_bootstrap(
                lineage_pairs(k3, results["parent_3k3"], family=family, transitions=3)
            )
            for family in FAMILIES
        }

        k3_accuracy = block([row for row in k3 if row["transitions"] == 3])["correct"] / 240
        k6_accuracy = block([row for row in k6 if row["transitions"] == 6])["correct"] / 240

        names = sorted({name for row in intervention_rows for name in row["scores"]})
        intervention = {
            name: {
                "implied": sum(
                    int(row["scores"].get(name, {}).get("implied", False))
                    for row in intervention_rows
                ),
                "total": sum(1 for row in intervention_rows if name in row["scores"]),
            }
            for name in names
        }
        donor_best = max(
            (value for key, value in intervention.items() if key in DONATIONS),
            key=lambda item: item["implied"] / item["total"],
            default={"implied": 0, "total": 1},
        )
        controls = {
            key: value for key, value in intervention.items()
            if key not in DONATIONS
        }
        control_best = max(
            (value["implied"] / value["total"] for value in controls.values()), default=0.0
        )
        parent_scores = read(OUT / "diagnose.json")["dev"]["3"] if (OUT / "diagnose.json").is_file() else None

        gates = {
            "k3_absolute_70": k3_accuracy >= GATES["k3_absolute"],
            "k3_minus_k1_10pp_two_families": sum(
                1 for value in family_effects.values() if value["mean"] >= GATES["k3_minus_k1"]
            ) >= 2,
            "k3_minus_k1_positive_lower": pooled["low"] > 0,
            "k6_absolute_50": k6_accuracy >= GATES["k6_absolute"],
            "k6_minus_k3_positive_lower": six["low"] > 0,
            "intervention_beats_controls": (
                donor_best["total"] > 0
                and donor_best["implied"] / donor_best["total"] > 0.5
                and donor_best["implied"] / donor_best["total"] > control_best
            ),
        }
        natural_summary = {
            "probe": {
                str(passes): {
                    model: {
                        "correct": block(
                            results[f"natural_{model}_probe_{passes}"]
                        )["correct"],
                        "complete": block(
                            results[f"natural_{model}_probe_{passes}"]
                        )["complete"],
                        "total": len(results[f"natural_{model}_probe_{passes}"]),
                    }
                    for model in ("parent", "child")
                }
                for passes in probe_depths
            },
            "free": {
                "3": {
                    model: {
                        "correct": block(results[f"natural_{model}_free_3"])["correct"],
                        "complete": block(results[f"natural_{model}_free_3"])["complete"],
                        "total": len(results[f"natural_{model}_free_3"]),
                    }
                    for model in ("parent", "child")
                }
            },
        }
        receipt = {
            "child": {
                "generation": child_manifest,
                "step": cstate.get("step"),
                "positions": cstate.get("positions"),
                "directory": str(cdir),
            },
            "parent": {
                "generation": PARENT,
                "step": pstate.get("step"),
                "positions": pstate.get("positions"),
            },
            "scores": {
                "parent_3_k3": {
                    "pooled": block(results["parent_3k3"]),
                    "families": families(results["parent_3k3"]),
                },

                "child_3_k1": {"families": families(k1)},
                "child_3_k3": {"families": families(k3)},
                "child_6_k3": {"families": families(k6_k3)},
                "child_6_k6": {"families": families(k6)},
            },
            "accuracy": {
                "child_k3_pooled": k3_accuracy,
                "child_k6_pooled": k6_accuracy,
            },
            "effects": {
                "child_k3_minus_k1": pooled,
                "child_k3_minus_k1_families": family_effects,
                "child_k6_minus_k3": six,
                "child_k3_minus_parent_k3": repair,
                "child_k3_minus_parent_k3_families": repair_families,
            },
            "natural": natural_summary,
            "one_fact_pairs": {
                "parent": families(results["pairs_parent"]),
                "child": families(results["pairs_child"]),
            },
            "interventions": {
                "pairs": len(intervention_rows),
                "conditions": intervention,
                "donor_best": donor_best,
                "control_best": control_best,
            },
            "parent_development_screen": parent_scores,
            "gates": gates,
            "passed": all(
                gates[key]
                for key in (
                    "k3_absolute_70",
                    "k3_minus_k1_10pp_two_families",
                    "k3_minus_k1_positive_lower",
                    "k6_absolute_50",
                    "k6_minus_k3_positive_lower",
                    "intervention_beats_controls",
                )
            ),
            "pairing": pairing,
            "phases_restored_from_cache": sorted(set(restored)),
            "decoding": {"max_tokens": 128, "greedy": True},
            "seconds": time.monotonic() - started,
            "peak_bytes": mx.get_peak_memory(),
        }
        receipt["receipt_sha256"] = None
        save(OUT / "eval.json", receipt)
        save_gz(OUT / "eval-cases.json.gz", {"scores": results, "interventions": intervention_rows})
        receipt["receipt_sha256"] = digest(OUT / "eval.json")
        save(OUT / "eval.json", receipt)
        print(json.dumps({k: v for k, v in receipt.items() if k not in ("pairing",)}, indent=1)[:7000])


if __name__ == "__main__":
    main()
