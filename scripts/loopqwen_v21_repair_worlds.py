"""Freeze the v2.1 repair cohorts.

Every panel here is generated from seeds that are disjoint from the parent's
training, development, holdout, natural and intervention cohorts. The repair
trains on one to three transitions only; four and six transition cases exist
solely for evaluation.

The ledger panels additionally carry, for every row, a per-pass text target built
from the verifier's exact intermediate state:

    STATE 2/3: qty=2,3,0 | price=3,2,3 | value=6,6,0 | total=12

That target is what the repaired checkpoint decodes through the ordinary
vocabulary head at exits 1..T-1. Gold continuation tokens are stored only in the
target lists, never inside a prompt.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from pathlib import Path

from loopqwen.io import digest, save
from loopqwen.worlds import reference
from loopqwen.worlds.generate import FAMILIES, generate, lineage_of, stable
from loopqwen.worlds.render import render
from loopqwen.worlds.verify import Verifier
from scripts.loopqwen_v21_worlds import case_id, load_gz, save_gz, tokenizer

DATA = Path("research/sources/loopqwen-v21/repair")
OUT = Path("docs/measurements/loopqwen-v21/repair")
SEED = 6100
DEV_SEED = 6200
EVAL_SEED = 6300
NATURAL_SEED = 8100
PAIR_SEED = 6500
PER_FAMILY = 224
DEV_LINEAGES = 40
EVAL_LINEAGES = 40
NATURAL_LINEAGES = 30


# ------------------------------------------------------------------ targets
def state_text(family, state, index, transitions):
    if family == "ledger":
        values = [state["stock"][i] * state["price"][i] for i in range(3)]
        return (
            f"STATE {index}/{transitions}: "
            f"qty={state['stock'][0]},{state['stock'][1]},{state['stock'][2]} | "
            f"price={state['price'][0]},{state['price'][1]},{state['price'][2]} | "
            f"value={values[0]},{values[1]},{values[2]} | total={state['total']}"
        )
    if family == "routing":
        return f"STATE {index}/{transitions}: node={state['node']}"
    allocation = state["allocation"]
    return (
        f"STATE {index}/{transitions}: "
        f"load={allocation[0]},{allocation[1]},{allocation[2]},{allocation[3]} | "
        f"feasible={'yes' if state['feasible'] else 'no'}"
    )


def build_state_targets(case):
    transitions = case["transitions"]
    return [
        state_text(case["family"], state, index, transitions)
        for index, state in enumerate(case["states"][:-1], start=1)
    ]


def render_case(case, style, *, variant, probe=True, missing=False, pair=None):
    body = render(case, style, probe=probe, missing=missing)
    free = render(case, style, probe=False, missing=missing)
    row = {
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
        "state_targets": build_state_targets(case),
    }
    if pair is not None:
        row["pair"] = pair
    return row


def tokenize_row(tok, row, *, probe=True):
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
    state_ids = [
        tok.encode(text + "<|im_end|>", add_special_tokens=False)
        for text in row.pop("state_targets")
    ]
    return {
        **{key: value for key, value in row.items() if key != "prompt"},
        "prompt_text": prompt,
        "prompt_ids": tok.encode(prompt, add_special_tokens=False),
        "free_ids": tok.encode(free_text, add_special_tokens=False),
        "answer_ids": tok.encode(answer, add_special_tokens=False),
        "state_target_ids": state_ids,
        "probe": probe,
    }


# -------------------------------------------------------------------- pairs
def _execute(instance):
    result = reference.execute(instance)
    return result if result["ok"] else None


def _variant(base, change):
    """Return a one-fact mutation of a ledger instance, or None if illegal."""
    instance = json.loads(json.dumps(base))
    kind, item, delta = change
    if kind == "price":
        instance["items"][item]["price"] = max(1, instance["items"][item]["price"] + delta)
    elif kind == "stock":
        instance["items"][item]["stock"] = max(0, instance["items"][item]["stock"] + delta)
    elif kind == "move":
        move = instance["moves"][item]
        if move["kind"] in ("receive", "ship"):
            move["value"] = max(1, move["value"] + delta)
        elif move["kind"] == "discount":
            move["value"] = 50 if move["value"] != 50 else 25
        else:
            move["value"] = 3 if move["value"] == 2 else 2
    else:
        raise ValueError(kind)
    if instance["items"] == base["items"] and instance["moves"] == base["moves"]:
        return None
    result = _execute(instance)
    if result is None:
        return None
    return instance, result


def derive_pair(case):
    """One price, quantity or operation change with every other fact fixed."""
    rng = random.Random(case["lineage"] + ":pair")
    base = case["instance"]
    plans = [
        ("price", rng.randrange(3), rng.choice((-1, 1))),
        ("stock", rng.randrange(3), rng.choice((-1, 1))),
        ("move", rng.randrange(len(base["moves"])), 1),
    ]
    rng.shuffle(plans)
    for plan in plans:
        made = _variant(base, plan)
        if made is None:
            continue
        instance, result = made
        if result["endpoint"] == case["endpoint"]:
            continue
        derived = {
            "family": "ledger",
            "instance": instance,
            "lineage": lineage_of(instance),
            "transitions": len(instance["moves"]),
            "states": result["states"],
            "endpoint": result["endpoint"],
        }
        return derived, {"kind": plan[0], "item": plan[1], "delta": plan[2]}
    return None, None


def ledger_pairs(cases, per_transitions=PER_FAMILY):
    pairs = []
    for transitions in (1, 2, 3):
        chosen = [case for case in cases if case["transitions"] == transitions]
        made = 0
        for case in chosen:
            derived, change = derive_pair(case)
            if derived is None:
                continue
            pair_id = stable({"base": case["lineage"], "derived": derived["lineage"]})[:24]
            pairs.append((case, derived, pair_id, change))
            made += 1
            if made >= per_transitions:
                break
    return pairs


# --------------------------------------------------------------- interventions
def routing_pairs(count=32, seed=PAIR_SEED):
    rng = random.Random(f"{seed}:repair-interventions")
    pairs = []
    attempts = 0
    while len(pairs) < count and attempts < count * 200:
        attempts += 1
        size = 8
        nodes = list("ABCDEFGH")
        edges = {}
        for node in range(size):
            for condition in range(4):
                edges[node, condition] = rng.choice([x for x in range(size) if x != node])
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


# ------------------------------------------------------------------- panels
def panel(family, transitions, count, *, seed, styles, variant):
    cases = generate(family, count, seed=seed, transitions=transitions)
    rows = []
    for index, case in enumerate(cases):
        style = styles[index % len(styles)]
        rows.append(render_case(case, style, variant=variant))
    return cases, rows


def verify_rows(rows, verifier):
    """Cross-check every frozen gold trajectory against the wasm verifier."""
    failures = []
    for row in rows:
        guest = verifier.step(row["instance"])
        if not guest.get("ok"):
            failures.append({"case_id": row["case_id"], "reason": "guest rejected", "guest": guest})
            continue
        if guest["states"] != row["gold_states"] or guest["endpoint"] != row["endpoint"]:
            failures.append(
                {
                    "case_id": row["case_id"],
                    "reason": "trajectory mismatch",
                    "guest": guest["endpoint"],
                    "gold": row["endpoint"],
                }
            )
    return failures


def build():
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tok = tokenizer()
    verifier = Verifier()

    train_rows = []
    train_cases = {}
    for family in FAMILIES:
        for transitions in (1, 2, 3):
            cases, rows = panel(
                family,
                transitions,
                PER_FAMILY,
                seed=SEED + 100 * transitions + 10 * FAMILIES.index(family),
                styles=("table", "work_order", "report"),
                variant="train",
            )
            train_cases.setdefault(family, []).extend(cases)
            train_rows.extend(rows)

    pair_rows = []
    pairs = ledger_pairs(train_cases["ledger"])
    for base, derived, pair_id, change in pairs:
        base_row = next(
            row for row in train_rows
            if row["lineage"] == base["lineage"] and row["family"] == "ledger"
        )
        pair_rows.append(
            render_case(
                derived,
                base_row["style"],
                variant="train-pair",
                pair={
                    "pair_id": pair_id,
                    "base_lineage": base["lineage"],
                    "base_case_id": base_row["case_id"],
                    "change": change,
                },
            )
        )

    dev_rows = []
    eval3_rows = []
    eval6_rows = []
    natural_rows = []
    for family in FAMILIES:
        for rendering in ("table", "work_order"):
            _cases, rows = panel(
                family, 3, DEV_LINEAGES,
                seed=DEV_SEED + 10 * FAMILIES.index(family) + (rendering == "work_order"),
                styles=(rendering,), variant="dev",
            )
            dev_rows.extend(rows)
        for rendering in ("table", "work_order"):
            _cases, rows = panel(
                family, 3, EVAL_LINEAGES,
                seed=EVAL_SEED + 100 * FAMILIES.index(family) + (rendering == "work_order"),
                styles=(rendering,), variant="eval",
            )
            eval3_rows.extend(rows)
            _cases, rows = panel(
                family, 6, EVAL_LINEAGES,
                seed=EVAL_SEED + 1000 + 100 * FAMILIES.index(family)
                + (rendering == "work_order"),
                styles=(rendering,), variant="eval",
            )
            eval6_rows.extend(rows)
        _cases, rows = panel(
            family, 3, NATURAL_LINEAGES,
            seed=NATURAL_SEED + 10 * FAMILIES.index(family),
            styles=("natural",), variant="natural",
        )
        natural_rows.extend(rows)
    _cases, missing_rows = panel(
        "ledger", 3, 10, seed=NATURAL_SEED + 1900, styles=("natural",), variant="missing"
    )
    for row in missing_rows:
        row["missing"] = True
        row["prompt"] = render(
            {"instance": row["instance"], "family": "ledger", "transitions": 3,
             "endpoint": row["endpoint"]},
            "natural", probe=True, missing=True,
        )["prompt"]
        row["free_prompt"] = render(
            {"instance": row["instance"], "family": "ledger", "transitions": 3,
             "endpoint": row["endpoint"]},
            "natural", probe=False, missing=True,
        )["prompt"]
        row["expected"] = "UNANSWERABLE"
        row["state_targets"] = []
    natural_rows.extend(missing_rows)

    eval_pair_rows = []
    _bases, base_rows = panel(
        "ledger", 3, 20, seed=EVAL_SEED + 5000, styles=("table",), variant="eval-pair"
    )
    for row in base_rows:
        eval_pair_rows.append(row)
    for row in base_rows:
        derived, change = derive_pair(
            {
                "instance": row["instance"],
                "endpoint": row["endpoint"],
                "states": row["gold_states"],
                "lineage": row["lineage"],
                "transitions": row["transitions"],
            }
        )
        if derived is None:
            continue
        made = render_case(
            derived, "table", variant="eval-pair-changed",
            pair={
                "pair_id": stable({"base": row["lineage"], "derived": derived["lineage"]})[:24],
                "base_lineage": row["lineage"],
                "change": change,
            },
        )
        eval_pair_rows.append(made)

    pairs32 = routing_pairs()

    files = {}
    panels = {
        "repair-train": train_rows + pair_rows,
        "repair-dev": dev_rows,
        "repair-eval-3": eval3_rows,
        "repair-eval-6": eval6_rows,
        "repair-eval-pairs": eval_pair_rows,
        "repair-natural": natural_rows,
    }
    trackers = load_overlap()
    overlaps = []
    for name, rows in panels.items():
        for row in rows:
            if row["lineage"] in trackers:
                overlaps.append({"panel": name, "lineage": row["lineage"]})
    if overlaps:
        raise SystemExit(f"{len(overlaps)} repair lineages overlap the parent cohorts")

    # Fitting and evaluation must share no lineage, in either direction.
    fitting = {row["lineage"] for row in train_rows + pair_rows}
    seen = {}
    for name, rows in panels.items():
        for row in rows:
            if name != "repair-train" and row["lineage"] in fitting:
                overlaps.append({"panel": name, "lineage": row["lineage"]})
            owner = seen.setdefault(row["lineage"], name)
            if owner != name:
                overlaps.append({"panel": name, "also_in": owner, "lineage": row["lineage"]})
    if overlaps:
        raise SystemExit(f"{len(overlaps)} repair lineages are reused across panels")

    verifier_failures = []
    for row in train_rows + pair_rows:
        if row["transitions"] not in (1, 2, 3):
            raise SystemExit("A four or six transition case entered the fitting panel")
    verifier_failures.extend(verify_rows(train_rows + pair_rows, verifier))
    verifier_failures.extend(verify_rows(dev_rows + eval3_rows + eval6_rows, verifier))
    verifier_failures.extend(verify_rows(natural_rows + eval_pair_rows, verifier))
    if verifier_failures:
        save(OUT / "verifier-failures.json", verifier_failures)
        raise SystemExit(f"{len(verifier_failures)} repair rows disagree with the verifier")

    for name, rows in panels.items():
        tokenized = [tokenize_row(tok, dict(row)) for row in rows]
        files[name] = save_gz(DATA / (name + ".json.gz"), tokenized)
    files["repair-pairs"] = save_gz(DATA / "repair-pairs.json.gz", pairs32)

    manifest = {
        "schema": 1,
        "seeds": {
            "train": SEED,
            "dev": DEV_SEED,
            "eval": EVAL_SEED,
            "natural": NATURAL_SEED,
            "pairs": PAIR_SEED,
        },
        "per_family_transitions": PER_FAMILY,
        "counts": {name: len(rows) for name, rows in panels.items()},
        "pairs": len(pairs32),
        "files": files,
        "state_target": "STATE k/T: qty=a,b,c | price=p,q,r | value=u,v,w | total=t",
        "split": (
            "Repair panels come from seeds disjoint from the parent train, dev, "
            "holdout, natural and intervention cohorts. Fitting cases are one to "
            "three transitions; six-transition cases exist only for evaluation."
        ),
        "verifier": verifier.identity(),
        "verifier_rows": len(train_rows) + len(pair_rows) + len(dev_rows)
        + len(eval3_rows) + len(eval6_rows) + len(natural_rows) + len(eval_pair_rows),
        "git": __import__("subprocess").check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    save(DATA / "manifest.json", manifest)
    save(OUT / "cohorts.json", manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=1))


def load_overlap():
    """Lineages used anywhere by the parent's frozen cohorts."""
    used = set()
    root = Path("research/sources/loopqwen-v21/worlds")
    for name in ("train", "dev", "holdout", "natural"):
        path = root / (name + ".json.gz")
        if not path.is_file():
            continue
        for row in load_gz(path):
            used.add(row["lineage"])
    return used


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build",))
    args = parser.parse_args()
    if args.action == "build":
        build()
