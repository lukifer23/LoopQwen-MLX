"""Build and verify the v2.1 world cohorts and differential suite.

The verifier is the checked-in wasm32 module. An independently written Python
reference must agree on every enrolled gold case and on the typed error suite.
Nothing in this script starts native MLX; tokenization uses the pinned export
tokenizer on CPU.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from pathlib import Path

from loopqwen.io import digest, save
from loopqwen.worlds import reference
from loopqwen.worlds.generate import FAMILIES, generate, stable
from loopqwen.worlds.render import render
from loopqwen.worlds.verify import Verifier, module_hash

ROOT = Path.cwd()
DATA = Path("research/sources/loopqwen-v21/worlds")
OUT = Path("docs/measurements/loopqwen-v21/worlds")
SEED = 2141


def save_gz(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True)
    return digest(path)


def load_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def case_id(case, style, variant="train"):
    return stable(
        {
            "lineage": case["lineage"],
            "style": style,
            "variant": variant,
            "transitions": case["transitions"],
        }
    )[:24]


def render_case(case, style, *, variant="train", probe=True, missing=False):
    body = render(case, style, probe=probe, missing=missing)
    free = render(case, style, probe=False, missing=missing)
    return {
        "case_id": case_id(case, style, variant),
        "family": case["family"],
        "lineage": case["lineage"],
        "transitions": case["transitions"],
        "style": style,
        "variant": variant,
        "instance": case["instance"],
        "gold_states": case["states"],
        "endpoint": case["endpoint"],
        "prompt": body["prompt"],
        "free_prompt": free["prompt"],
        "expected": body["expected"],
        "missing": missing,
        "probe": probe,
    }


def state_labels(case):
    family = case["family"]
    labels = []
    for index, state in enumerate(case["states"][:-1], start=1):
        if family == "routing":
            values = {"node": state["node"]}
        elif family == "ledger":
            values = {
                "stock0": state["stock"][0],
                "stock1": state["stock"][1],
                "stock2": state["stock"][2],
                "total": state["total"],
            }
        else:
            values = {
                "power0": state["allocation"][0],
                "power1": state["allocation"][1],
                "power2": state["allocation"][2],
                "power3": state["allocation"][3],
            }
        labels.append({"pass": index, "values": values})
    return labels


# ------------------------------------------------------------- differential
def misspecifications(case):
    import copy

    family = case["family"]
    base = copy.deepcopy(case["instance"])
    variants = []

    def add(name, mutate, code):
        value = copy.deepcopy(base)
        mutate(value)
        variants.append((name, value, code))

    if family == "routing":
        add("leg_range", lambda i: i.__setitem__("moves", [9]), "E_SCHEMA")
        add("leg_empty", lambda i: i.__setitem__("moves", []), "E_BUDGET")
        add("node_range", lambda i: i.__setitem__("start", 99), "E_RANGE")

        def duplicate(instance):
            instance["edges"].append(dict(instance["edges"][0]))

        add("duplicate_edge", duplicate, "E_SCHEMA")
        def illegal_leg(instance):
            used = {edge["on"] for edge in instance["edges"] if edge["from"] == instance["start"]}
            missing = next(index for index in range(4) if index not in used)
            instance["moves"] = [missing]

        add("illegal_leg", illegal_leg, "E_ILLEGAL")
    elif family == "ledger":
        add("ship_over", lambda i: i.__setitem__("moves", [{"kind": "ship", "item": 0, "value": 40}]), "E_ILLEGAL")
        add("split_inexact", lambda i: i.__setitem__("moves", [{"kind": "split", "item": 0, "value": 3}]), "E_ILLEGAL")
        add("discount_range", lambda i: i.__setitem__("moves", [{"kind": "discount", "item": 0, "value": 33}]), "E_RANGE")
        add("item_range", lambda i: i.__setitem__("moves", [{"kind": "receive", "item": 9, "value": 1}]), "E_SCHEMA")
        add("too_many", lambda i: i.__setitem__("moves", i["moves"] * 3), "E_BUDGET")
    else:
        add("assign_over", lambda i: i.__setitem__("moves", [{"kind": "assign", "from": 0, "to": 0, "amount": 10}]), "E_ILLEGAL")
        add("shift_over", lambda i: i.__setitem__("moves", [{"kind": "shift", "from": 0, "to": 1, "amount": 10}]), "E_ILLEGAL")
        add("too_many", lambda i: i.__setitem__("moves", i["moves"] * 3), "E_BUDGET")
        add("capacity_conflict", lambda i: i["entities"][0].__setitem__("demand", 20), "E_RANGE")
        add("entity_range", lambda i: i.__setitem__("entities", i["entities"][:3]), "E_SCHEMA")
    return variants


def differential():
    OUT.mkdir(parents=True, exist_ok=True)
    verifier = Verifier()
    rows = []
    failures = []
    for family in FAMILIES:
        for transitions in (1, 2, 3, 6):
            cases = generate(family, 24, seed=SEED + transitions, transitions=transitions)
            for case in cases:
                python = reference.execute(case["instance"])
                guest = verifier.step(case["instance"])
                if not python["ok"] or not guest.get("ok"):
                    failures.append({"case": case["lineage"], "python": python, "guest": guest})
                    continue
                if python["endpoint"] != guest["endpoint"] or python["states"] != guest["states"]:
                    failures.append(
                        {
                            "case": case["lineage"],
                            "python": python,
                            "guest": guest,
                            "reason": "trajectory mismatch",
                        }
                    )
                check = verifier.check(case["instance"], case["endpoint"])
                if not check.get("matched"):
                    failures.append({"case": case["lineage"], "reason": "check failed"})
    for family in FAMILIES:
        case = generate(family, 1, seed=SEED + 99, transitions=3)[0]
        for name, instance, expected_code in misspecifications(case):
            python = reference.execute(instance)
            guest = verifier.step(instance)
            rows.append(
                {
                    "family": family,
                    "variant": name,
                    "python": python,
                    "guest": guest,
                    "expected_code": expected_code,
                }
            )
            if python["ok"] == guest.get("ok"):
                if python["ok"]:
                    failures.append({"family": family, "variant": name, "reason": "both accepted"})
                elif python["error"] != guest.get("error"):
                    failures.append(
                        {
                            "family": family,
                            "variant": name,
                            "reason": "different error",
                            "python": python,
                            "guest": guest,
                        }
                    )
            elif python["ok"] != guest.get("ok"):
                failures.append(
                    {
                        "family": family,
                        "variant": name,
                        "reason": "acceptance disagreement",
                        "python": python,
                        "guest": guest,
                    }
                )
    malformed = verifier.call_bytes(b"{")
    oversized = verifier.call_bytes(b"x" * 70_000)
    starved = verifier.call(
        {
            "op": "step",
            "instance": generate("ledger", 1, seed=SEED, transitions=3)[0]["instance"],
        },
        fuel=800,
    )
    budget_rows = {
        "malformed_json": malformed,
        "oversized_input": oversized,
        "starved_fuel": starved,
    }
    if malformed.get("error") != "E_JSON" or oversized.get("error") != "E_BUDGET":
        failures.append({"budget": budget_rows})
    passed = not failures
    receipt = {
        "passed": passed,
        "seed": SEED,
        "verifier": verifier.identity(),
        "gold_cases_per_family": 24 * 4,
        "gold_cases": len(FAMILIES) * 24 * 4,
        "misspecification_variants": rows,
        "budget": budget_rows,
        "failures": failures,
        "replay": "python -m scripts.loopqwen_v21_worlds replay <cohort> <case_id>",
    }
    save(OUT / "differential.json", receipt)
    print(json.dumps({"passed": passed, "failures": len(failures), "module": module_hash()}, indent=1))
    if not passed:
        raise SystemExit("Differential suite failed")


# ------------------------------------------------------------------ cohorts
def interventions(count=32, seed=SEED):
    rng = random.Random(f"{seed}:interventions")
    pairs = []
    attempts = 0
    while len(pairs) < count and attempts < count * 200:
        attempts += 1
        nodes = list("ABCDEFGH")
        size = 8
        edges = {}
        for node in range(size):
            for condition in (1, 2):
                edges[node, condition] = rng.choice([x for x in range(size) if x != node])
            edges[node, 0] = rng.choice([x for x in range(size) if x != node])
            edges[node, 3] = rng.choice([x for x in range(size) if x != node])
        recipient_start, donor_start = 0, 1
        state_r = edges[recipient_start, 0]
        state_d = edges[donor_start, 3]
        if state_r == state_d:
            continue
        same = [
            (start, condition)
            for start in range(size)
            for condition in range(4)
            if edges[start, condition] == state_r and (start, condition) != (recipient_start, 0)
        ]
        if not same:
            continue
        same_start, same_condition = same[0]
        edge_rows = [
            {"from": source, "on": condition, "to": target}
            for (source, condition), target in sorted(edges.items())
        ]
        recipient = {
            "family": "routing",
            "nodes": nodes,
            "edges": edge_rows,
            "start": recipient_start,
            "moves": [0, 1, 2],
        }
        donor = {**recipient, "start": donor_start, "moves": [3, 1, 2]}
        same_state = {**recipient, "start": same_start, "moves": [same_condition, 1, 2]}
        implied = reference.execute({**recipient, "start": state_d, "moves": [1, 2]})
        baseline = reference.execute(recipient)
        control = reference.execute(same_state)
        if not implied["ok"] or not baseline["ok"] or not control["ok"]:
            continue
        if implied["endpoint"] == baseline["endpoint"]:
            continue
        pairs.append(
            {
                "pair_id": stable({"p": recipient, "d": donor})[:24],
                "recipient": recipient,
                "donor": donor,
                "same_state": same_state,
                "recipient_endpoint": baseline["endpoint"],
                "donor_endpoint": reference.execute(donor)["endpoint"],
                "same_endpoint": control["endpoint"],
                "implied_endpoint": implied["endpoint"],
                "state_recipient": state_r,
                "state_donor": state_d,
                "remaining_moves": [1, 2],
            }
        )
    return pairs


def tokenizer():
    from loopqwen.export_runtime import load_export_tokenizer

    directory = Path("exports/standalone-middle-576/base")
    config = json.loads((directory / "config.json").read_text())
    return load_export_tokenizer(
        directory, eos_token_ids=[config["text_config"]["eos_token_id"]]
    )


def tokenize(tok, row, *, probe=True):
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    free_text = tok.apply_chat_template(
        [{"role": "user", "content": row["free_prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    answer = ("FINAL: " if row["probe"] else "") + row["expected"] + "<|im_end|>"
    prompt_ids = tok.encode(prompt, add_special_tokens=False)
    free_ids = tok.encode(free_text, add_special_tokens=False)
    answer_ids = tok.encode(answer, add_special_tokens=False)
    return {
        **{key: value for key, value in row.items() if key not in ("prompt",)},
        "prompt_text": prompt,
        "prompt_ids": prompt_ids,
        "free_ids": free_ids,
        "answer_ids": answer_ids,
        "state_labels": state_labels(
            {
                **row,
                "family": row["family"],
                "states": row["gold_states"],
            }
        ),
        "probe": probe,
    }


def build_cohorts():
    DATA.mkdir(parents=True, exist_ok=True)
    train = []
    for family in FAMILIES:
        for transitions in (1, 2, 3):
            cases = generate(
                family, 334, seed=SEED + 1000 + transitions, transitions=transitions
            )
            for index, case in enumerate(cases):
                style = ("table", "work_order", "report")[index % 3]
                train.append(render_case(case, style, variant="train"))
    dev = []
    holdout = []
    natural = []
    for family in FAMILIES:
        for transitions in (1, 3, 6):
            cases = generate(family, 40, seed=SEED + 2000 + transitions, transitions=transitions)
            for index, case in enumerate(cases):
                if transitions in (1, 3):
                    dev.append(render_case(case, "table", variant="dev"))
                for style in ("table", "work_order"):
                    holdout.append(render_case(case, style, variant="holdout"))
                natural.append(render_case(case, "natural", variant="natural"))
        # Missing-information diagnostics change the surface and the endpoint.
        cases = generate(family, 20, seed=SEED + 3000, transitions=3)
        for index, case in enumerate(cases):
            if family == "ledger":
                natural.append(render_case(case, "table", variant="missing", missing=True))
    pairs = interventions()
    tok = tokenizer()
    files = {}
    for name, rows, probe in (
        ("train", train, True),
        ("dev", dev, True),
        ("holdout", holdout, True),
        ("natural", natural, True),
    ):
        tokenized = [tokenize(tok, row, probe=probe) for row in rows]
        files[name] = save_gz(DATA / (name + ".json.gz"), tokenized)
    files["interventions"] = save_gz(DATA / "interventions.json.gz", pairs)
    prompts = {row["case_id"] for row in holdout}
    manifest = {
        "seed": SEED,
        "families": list(FAMILIES),
        "counts": {
            "train": len(train),
            "dev": len(dev),
            "holdout": len(holdout),
            "natural": len(natural),
            "interventions": len(pairs),
        },
        "files": files,
        "holdout_cases": len(prompts),
        "split": (
            "Training, development, holdout and natural lineages come from disjoint "
            "generator seeds. Holdout hashes are frozen before fitting."
        ),
        "git": __import__("subprocess").check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "verifier": Verifier().identity(),
    }
    save(DATA / "manifest.json", manifest)
    save(OUT / "cohorts.json", manifest)
    print(json.dumps(manifest["counts"], indent=1))
    return manifest


def replay(cohort, case_id_value):
    rows = load_gz(DATA / (cohort + ".json.gz"))
    if cohort == "interventions":
        row = next(item for item in rows if item["pair_id"] == case_id_value)
        instance = row["recipient"]
    else:
        row = next(item for item in rows if item["case_id"] == case_id_value)
        instance = row["instance"]
    guest = Verifier().step(instance)
    print(json.dumps({"row": row, "verifier": guest}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("differential", "cohorts", "replay"))
    parser.add_argument("values", nargs="*")
    args = parser.parse_args()
    if args.action == "differential":
        differential()
    elif args.action == "cohorts":
        build_cohorts()
    else:
        replay(args.values[0], args.values[1])
