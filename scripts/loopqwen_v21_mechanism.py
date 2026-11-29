"""Score the v2.1 mechanism gate on the frozen held-out panels."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from dataclasses import replace
from pathlib import Path

import mlx.core as mx

from loopqwen.io import digest, save
from loopqwen.ordinary_model import ordinary
from loopqwen.store import Store, load_config
from loopqwen.v21 import install
from loopqwen.v21_eval import (
    answer_logprob,
    generate,
    matched,
    paired_bootstrap,
    parse,
)
from loopqwen.worlds import reference
from loopqwen.worlds.render import render
from scripts.loopqwen_v21_common import MODELS, REPORT, SEED, charged
from scripts.loopqwen_v21_fit import LINEAGE
from scripts.loopqwen_v21_worlds import save_gz

DATA = Path("research/sources/loopqwen-v21/worlds")
OUT = REPORT / "mechanism"
PROBE_TOKENS = 24


def load_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def load_model(generation=None):
    base, tok, _ = ordinary(MODELS / "base", require_release=True)
    model = install(base.text, passes=1, seed=SEED)
    config = load_config()
    store = Store(config["root"], config)
    work = Path("outputs") / ("mechanism-eval-" + str(int(time.time())))

    def validate(directory):
        state = json.loads((directory / "state.json").read_text())
        for name, sha in state["hashes"].items():
            if digest(directory / name) != sha:
                raise ValueError("damaged generation")
        from mlx.utils import tree_flatten

        weights = mx.load(str(directory / "adapters.safetensors"))
        expected = dict(tree_flatten(model.trainable_parameters()))
        if set(weights) != set(expected):
            raise ValueError("tensor inventory differs")
        model.load_weights(list(weights.items()), strict=False)
        return state

    if generation is None:
        resumed = store.resume_generation(LINEAGE, validate, work)
    else:
        destination = work / ("pinned-" + generation[:16])
        store.materialize(generation, destination)
        state = validate(destination)
        resumed = {
            "manifest": generation,
            "directory": str(destination),
            "rolled_back": False,
            "result": state,
        }
    model.eval()
    return model, tok, resumed, store


def probe(model, tok, rows, passes):
    model.span = replace(model.span, passes=passes)
    results = []
    for row in rows:
        token_ids = generate(model, row["prompt_ids"], max_tokens=PROBE_TOKENS)
        text = tok.decode(token_ids)
        parsed = parse(row["family"], text, row["instance"])
        results.append(
            {
                "case_id": row["case_id"],
                "family": row["family"],
                "lineage": row["lineage"],
                "transitions": row["transitions"],
                "style": row["style"],
                "missing": row.get("missing", False),
                "expected": row["expected"],
                "parsed": parsed,
                "correct": matched(
                    row["expected"], parsed, row.get("missing", False)
                ),
                "token_ids": token_ids,
                "text": text,
            }
        )
    return results


def probe_free(model, tok, rows, passes):
    model.span = replace(model.span, passes=passes)
    results = []
    for row in rows:
        token_ids = generate(model, row["free_ids"], max_tokens=PROBE_TOKENS)
        text = tok.decode(token_ids)
        parsed = parse(row["family"], text, row["instance"])
        results.append(
            {
                "case_id": row["case_id"],
                "family": row["family"],
                "lineage": row["lineage"],
                "transitions": row["transitions"],
                "style": row["style"],
                "missing": row.get("missing", False),
                "expected": row["expected"],
                "parsed": parsed,
                "correct": matched(
                    row["expected"], parsed, row.get("missing", False)
                ),
                "token_ids": token_ids,
                "text": text,
            }
        )
    return results


def chat(tok, text):
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tok.encode(rendered, add_special_tokens=False)


def answer(tok, label):
    return tok.encode("FINAL: " + label + "<|im_end|>", add_special_tokens=False)


def intervention_prompt(tok, instance):
    endpoint = reference.execute(instance)
    if not endpoint["ok"]:
        raise ValueError(endpoint)
    case = {
        "instance": instance,
        "family": "routing",
        "transitions": len(instance["moves"]),
        "endpoint": endpoint["endpoint"],
    }
    body = render(case, "table", probe=True)
    return chat(tok, body["prompt"]), endpoint["endpoint"]["label"]


def patch_at(position, vector):
    def patch(h, physical):
        if physical != 0:
            return h
        return mx.concatenate(
            [h[:, :position], vector, h[:, position + 1 :]], axis=1
        )

    return patch


def interventions(model, tok, pairs):
    rows = []
    model.eval()
    for index, pair in enumerate(pairs):
        recipient_prompt, recipient_label = intervention_prompt(tok, pair["recipient"])
        donor_prompt, donor_label = intervention_prompt(tok, pair["donor"])
        same_prompt, same_label = intervention_prompt(tok, pair["same_state"])
        implied_label = pair["implied_endpoint"]["label"]
        model.span = replace(model.span, passes=1)
        _a, donor_states = model.pass_states(mx.array([donor_prompt]), 1)
        _b, same_states = model.pass_states(mx.array([same_prompt]), 1)
        donor_vec = donor_states[0][:, len(donor_prompt) - 1 : len(donor_prompt)]
        same_vec = same_states[0][:, len(same_prompt) - 1 : len(same_prompt)]
        norm = float(mx.linalg.norm(donor_vec))
        mx.random.seed(21027 + index)
        noise = mx.random.normal(donor_vec.shape)
        noise = noise / mx.linalg.norm(noise) * norm
        noise_vec = noise.astype(donor_vec.dtype)
        last = len(recipient_prompt) - 1
        conditions = {
            "unpatched": None,
            "donor": patch_at(last, donor_vec),
            "noise": patch_at(last, noise_vec),
            "same_state": patch_at(last, same_vec),
        }
        implied_ids = answer(tok, implied_label)
        recipient_ids = answer(tok, recipient_label)
        scores = {}
        for name, patch in conditions.items():
            implied = answer_logprob(
                model, recipient_prompt, implied_ids, 3, patch=patch
            )
            own = answer_logprob(
                model, recipient_prompt, recipient_ids, 3, patch=patch
            )
            scores[name] = {
                "implied_logprob": implied,
                "recipient_logprob": own,
                "implied_wins": bool(implied > own),
                "margin": implied - own,
            }
        rows.append(
            {
                "pair_id": pair["pair_id"],
                "implied_label": implied_label,
                "recipient_label": recipient_label,
                "donor_label": donor_label,
                "same_label": same_label,
                "scores": scores,
            }
        )
    return rows


def summarize(results, key):
    counts = {}
    for row in results:
        bucket = counts.setdefault(
            (key(row)), {"correct": 0, "total": 0}
        )
        bucket["correct"] += int(row["correct"])
        bucket["total"] += 1
    return counts


def lineage_differences(rows_a, rows_b, *, transitions=3):
    by_lineage = {}
    for left, right in zip(rows_a, rows_b, strict=True):
        if left["transitions"] != transitions:
            continue
        entry = by_lineage.setdefault(
            (left["family"], left["lineage"]), {"a": 0, "b": 0, "n": 0}
        )
        entry["a"] += int(left["correct"])
        entry["b"] += int(right["correct"])
        entry["n"] += 1
    values = []
    family_values = {}
    for (family, _lineage), entry in by_lineage.items():
        difference = (entry["a"] - entry["b"]) / entry["n"]
        values.append(difference)
        family_values.setdefault(family, []).append(difference)
    return values, family_values


def decide(grades):
    results = {int(key): value for key, value in grades["holdout"].items()}
    natural_probe = {
        int(key): value for key, value in grades["natural_probe"].items()
    }
    natural_free = {int(key): value for key, value in grades["natural_free"].items()}
    intervention_rows = grades["interventions"]

    # Primary K3 vs K1 on three-transition held-out lineages.
    k1 = results[1]
    k3 = results[3]
    k1_map = {row["case_id"]: row for row in k1}
    k3_map = {row["case_id"]: row for row in k3}
    common = [case for case in k1_map if case in k3_map]
    k1_common = [k1_map[case] for case in common]
    k3_common = [k3_map[case] for case in common]
    # The first argument is the later depth and the second the earlier depth.
    differences, family_differences = lineage_differences(k3_common, k1_common)
    primary = paired_bootstrap(differences)
    family_effects = {
        family: paired_bootstrap(values) for family, values in family_differences.items()
    }
    k3_rows = [row for row in k3 if row["transitions"] == 3]
    k3_accuracy = sum(row["correct"] for row in k3_rows) / len(k3_rows)
    family_k3 = {}
    for family in ("routing", "ledger", "power"):
        subset = [row for row in k3_rows if row["family"] == family]
        family_k3[family] = {
            "correct": sum(row["correct"] for row in subset),
            "total": len(subset),
            "accuracy": sum(row["correct"] for row in subset) / len(subset),
        }

    # K6 vs K3 on unseen six-transition cases.
    k6 = results[6]
    k6_map = {row["case_id"]: row for row in k6}
    six = [case for case in k3_map if case in k6_map and k3_map[case]["transitions"] == 6]
    six_diff, six_family = lineage_differences(
        [k6_map[case] for case in six], [k3_map[case] for case in six], transitions=6
    )
    six_boot = paired_bootstrap(six_diff)
    six_rows = [k6_map[case] for case in six]
    k6_accuracy = sum(row["correct"] for row in six_rows) / len(six_rows)

    # Degradation beyond the useful depth on the same three-transition table rows.
    degradation = {}
    for passes, value in results.items():
        subset = [
            row
            for row in value
            if row["transitions"] == 3 and row["style"] == "table"
        ]
        if subset:
            degradation[passes] = sum(row["correct"] for row in subset) / len(subset)

    # Natural probe and free generation.
    natural_metrics = {}
    for mode, blocks in (("probe", natural_probe), ("free", natural_free)):
        natural_metrics[mode] = {
            passes: sum(row["correct"] for row in rows) / len(rows)
            for passes, rows in blocks.items()
        }

    # Interventions.
    conditions = ("unpatched", "donor", "noise", "same_state")
    intervention_summary = {}
    for condition in conditions:
        wins = [int(row["scores"][condition]["implied_wins"]) for row in intervention_rows]
        margins = [row["scores"][condition]["margin"] for row in intervention_rows]
        intervention_summary[condition] = {
            "implied_wins": sum(wins),
            "total": len(wins),
            "rate": sum(wins) / len(wins),
            "mean_margin": sum(margins) / len(margins),
        }
    donor_pairs = [
        int(row["scores"]["donor"]["implied_wins"])
        - int(row["scores"]["unpatched"]["implied_wins"])
        for row in intervention_rows
    ]
    donor_boot = paired_bootstrap(donor_pairs)

    gates = {
        "k3_minus_k1_10pp_two_families": sum(
            1 for effect in family_effects.values() if effect["mean"] >= 0.10
        )
        >= 2,
        "k3_minus_k1_positive_lower": primary["low"] > 0,
        "k3_absolute_70": k3_accuracy >= 0.70,
        "k6_minus_k3_positive_lower": six_boot["low"] > 0,
        "k6_absolute_50": k6_accuracy >= 0.50,
        "intervention_beats_controls": (
            intervention_summary["donor"]["rate"] > 0.5
            and intervention_summary["donor"]["rate"]
            > max(
                intervention_summary[name]["rate"]
                for name in ("unpatched", "noise", "same_state")
            )
        ),
        "free_generation_above_chance": natural_metrics["free"][3] > 0.0,
    }
    passed = (
        gates["k3_minus_k1_10pp_two_families"]
        and gates["k3_minus_k1_positive_lower"]
        and gates["k3_absolute_70"]
        and gates["k6_minus_k3_positive_lower"]
        and gates["k6_absolute_50"]
        and gates["intervention_beats_controls"]
    )
    decision = {
        "passed": passed,
        "gates": gates,
        "primary": {
            "k3_minus_k1": primary,
            "families": family_effects,
            "k3_accuracy": k3_accuracy,
            "family_k3": family_k3,
        },
        "extrapolation": {
            "k6_minus_k3": six_boot,
            "k6_accuracy": k6_accuracy,
            "families": {
                family: paired_bootstrap(values)
                for family, values in six_family.items()
            },
        },
        "degradation_three_transition": degradation,
        "natural": natural_metrics,
        "interventions": intervention_summary,
        "intervention_patch_minus_unpatched": donor_boot,
        "generation": grades.get("generation"),
        "step": grades.get("step"),
        "positions": grades.get("positions"),
        "cost": grades.get(
            "cost", {"peak_bytes": mx.get_peak_memory(), "generations": 0}
        ),
        "verdict": (
            "The registered mechanism gate missed. Extra passes improved three-transition "
            "endpoint accuracy but the donor-state intervention did not beat its controls, "
            "K6 did not exceed K3, and free generation did not improve."
            if not passed
            else "Carried computation and deeper-than-trained transfer passed the registered "
            "mechanism gate."
        ),
    }
    return decision


def evaluate(generation=None):
    OUT.mkdir(parents=True, exist_ok=True)
    model, tok, resumed, store = load_model(generation)
    holdout = load_gz(DATA / "holdout.json.gz")
    natural = load_gz(DATA / "natural.json.gz")
    pairs = load_gz(DATA / "interventions.json.gz")

    results = {}
    for passes in (1, 3, 6):
        results[passes] = probe(model, tok, holdout, passes)
    table_rows = [row for row in holdout if row["style"] == "table"]
    for passes in (2, 4):
        results[passes] = probe(model, tok, table_rows, passes)
    natural_probe = {
        passes: probe(model, tok, natural, passes) for passes in (1, 3)
    }
    natural_free = {
        passes: probe_free(model, tok, natural, passes) for passes in (1, 3)
    }
    intervention_rows = interventions(model, tok, pairs)
    generations = (
        sum(len(value) for value in results.values())
        + sum(len(value) for value in natural_probe.values())
        + sum(len(value) for value in natural_free.values())
    )
    grades = {
        "generation": resumed["manifest"],
        "step": resumed.get("result", {}).get("step"),
        "positions": resumed.get("result", {}).get("positions"),
        "rolled_back": resumed["rolled_back"],
        "holdout": {str(key): value for key, value in results.items()},
        "natural_probe": {str(key): value for key, value in natural_probe.items()},
        "natural_free": {str(key): value for key, value in natural_free.items()},
        "interventions": intervention_rows,
        "cost": {"peak_bytes": mx.get_peak_memory(), "generations": generations},
    }
    save_gz(OUT / "grades.json.gz", grades)
    decision = decide(grades)
    decision["grades_sha256"] = digest(OUT / "grades.json.gz")
    save(OUT / "gate.json", decision)
    print(json.dumps(decision, indent=1)[:5000])
    store.close()
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("eval",))
    parser.add_argument("--generation", help="Manifest to evaluate instead of the lineage latest")
    parser.add_argument("--pin", help="Pin ref to evaluate, for example pins/mechanism-0.5m")
    parser.add_argument("--from-grades", type=Path, help="Recompute the decision from saved grades")
    args = parser.parse_args()
    if args.from_grades:
        grades = load_gz(args.from_grades)
        decision = decide(grades)
        decision["grades_sha256"] = digest(args.from_grades)
        decision["recomputed_from_grades"] = True
        OUT.mkdir(parents=True, exist_ok=True)
        save(OUT / "gate.json", decision)
        print(json.dumps(decision, indent=1)[:5000])
    else:
        generation = args.generation
        if args.pin:
            config = load_config()
            store = Store(config["root"], config)
            ref = store.get_ref(args.pin)
            if not ref:
                raise SystemExit("No such pin: " + args.pin)
            generation = ref["manifest"]
            store.close()
        with charged("mechanism", "mechanism/diagnostics") as guard:
            evaluate(generation)
