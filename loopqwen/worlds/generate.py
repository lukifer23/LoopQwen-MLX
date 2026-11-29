"""Deterministic generators for the three v2.1 worlds.

Every instance is a typed object with a canonical lineage hash. Renderings are
separate; the same instance can be shown as a table, a work order or a report.
Generation never uses a model.
"""

from __future__ import annotations

import hashlib
import json
import random

from . import reference

FAMILIES = ("routing", "ledger", "power")
CONDITIONS = ("cold", "rush", "fragile", "standard")
ROUTING_LABELS = tuple("ABCDEFGHIJKLMNOP")
LEDGER_ITEMS = (
    "bolt", "crate", "gasket", "hinge", "lamp", "motor", "nut", "panel",
    "roller", "seal", "shaft", "valve",
)
POWER_ENTITIES = (
    "north", "south", "east", "west", "harbor", "ridge", "union", "yard",
)


def stable(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def lineage_of(instance):
    body = {key: value for key, value in instance.items() if key not in ("moves",)}
    return stable({"family": instance["family"], "world": body})


def _routing(rng, transitions, nodes, distractors, labels=ROUTING_LABELS):
    labels = list(labels[:nodes])
    rng.shuffle(labels)
    start = rng.randrange(nodes)
    edges = {}
    used = set()
    path = [start]
    node = start
    for _ in range(transitions):
        condition = rng.randrange(4)
        while (node, condition) in used:
            condition = (condition + 1) % 4
        target = rng.choice([index for index in range(nodes) if index != node])
        edges[node, condition] = target
        used.add((node, condition))
        node = target
        path.append(node)
    for _ in range(distractors):
        source = rng.randrange(nodes)
        condition = rng.randrange(4)
        if (source, condition) in used:
            continue
        target = rng.randrange(nodes)
        if target == source:
            continue
        edges[source, condition] = target
        used.add((source, condition))
    return {
        "family": "routing",
        "nodes": labels,
        "edges": [
            {"from": source, "on": condition, "to": target}
            for (source, condition), target in sorted(edges.items())
        ],
        "start": start,
        "moves": [
            next(
                condition
                for (source, condition), target in edges.items()
                if source == path[index] and target == path[index + 1]
            )
            for index in range(transitions)
        ],
    }


def _ledger(rng, transitions, items=LEDGER_ITEMS):
    names = rng.sample(items, 3)
    stock = [rng.randrange(0, 5) for _ in range(3)]
    price = [rng.randrange(1, 4) for _ in range(3)]
    moves = []
    trial = {
        "family": "ledger",
        "items": [
            {"name": names[index], "stock": stock[index], "price": price[index]}
            for index in range(3)
        ],
        "moves": [],
    }
    for step in range(transitions):
        for attempt in range(40):
            if step % 2 == 0:
                kind = rng.choice(("receive", "ship"))
            else:
                kind = rng.choice(("discount", "split"))
            item = rng.randrange(3)
            if kind in ("receive", "ship"):
                value = rng.randint(1, 2)
            elif kind == "discount":
                value = rng.choice((10, 20, 25, 50))
            else:
                value = rng.choice((2, 3))
            trial["moves"] = [*moves, {"kind": kind, "item": item, "value": value}]
            if reference.execute(trial)["ok"]:
                moves.append({"kind": kind, "item": item, "value": value})
                break
        else:
            return None
    query = moves[-1]["item"]
    return {**trial, "moves": moves, "query": query}


def _power(rng, transitions, names=POWER_ENTITIES):
    chosen = rng.sample(names, 4)
    if transitions == 1:
        demand = [0, 0, 0, 0]
        demand[rng.randrange(4)] = rng.randint(1, 4)
        capacity = [demand[index] + rng.randint(1, 3) for index in range(4)]
        moves = [
            {"kind": "assign", "from": demand.index(next(d for d in demand if d)),
             "to": 0, "amount": next(d for d in demand if d)}
        ]
    else:
        modes = ("feasible", "partial") if transitions == 2 else ("feasible", "shift", "partial")
        mode = rng.choice(modes)
        if mode == "feasible":
            active = transitions - 1
        elif mode == "shift":
            active = transitions - 2
        else:
            active = min(2, transitions - 1)
        active = max(1, min(active, 4))
        demand = [0, 0, 0, 0]
        for index in rng.sample(range(4), active):
            demand[index] = rng.randint(1, 5)
        if sum(demand) == 0:
            return None
        capacity = [
            demand[index] + rng.randint(1, 3) if demand[index] else rng.randint(1, 4)
            for index in range(4)
        ]
        order = [index for index in range(4) if demand[index]]
        rng.shuffle(order)
        if mode == "partial":
            order = order[:-1]
        moves = [
            {"kind": "assign", "from": index, "to": 0, "amount": demand[index]}
            for index in order
        ]
        if mode == "shift":
            source = order[0]
            targets = [
                index for index in range(4)
                if index != source and allocation_room(capacity, demand, index) > 0
            ]
            if not targets:
                return None
            target = rng.choice(targets)
            amounts = [amount for amount in (1, 2, 3) if amount <= demand[source]]
            if not amounts:
                return None
            amount = rng.choice(amounts)
            if demand[source] < amount:
                return None
            if demand[target] + amount > capacity[target]:
                return None
            moves.append(
                {"kind": "shift", "from": source, "to": target, "amount": amount}
            )
        while len(moves) < transitions:
            moves.append({"kind": "verify", "from": 0, "to": 0, "amount": 0})
        moves = moves[:transitions]
        if moves[-1]["kind"] != "verify":
            moves[-1] = {"kind": "verify", "from": 0, "to": 0, "amount": 0}
    instance = {
        "family": "power",
        "entities": [
            {"name": chosen[index], "capacity": capacity[index], "demand": demand[index]}
            for index in range(4)
        ],
        "moves": moves,
    }
    result = reference.execute(instance)
    if not result["ok"]:
        return None
    return instance


def allocation_room(capacity, demand, index):
    return capacity[index] - demand[index]


def make(family, rng, transitions, difficulty=1):
    if family == "routing":
        instance = _routing(
            rng,
            transitions,
            nodes=min(6 + 2 * difficulty, 16),
            distractors=2 + difficulty,
        )
    elif family == "ledger":
        instance = _ledger(rng, transitions)
    elif family == "power":
        instance = _power(rng, transitions)
    else:
        raise ValueError(family)
    if instance is None:
        return None
    result = reference.execute(instance)
    if not result["ok"]:
        return None
    return {
        "instance": instance,
        "lineage": lineage_of(instance),
        "transitions": transitions,
        "family": family,
        "states": result["states"],
        "endpoint": result["endpoint"],
    }


def generate(family, count, *, seed, transitions, difficulty=1):
    rng = random.Random(f"{seed}:{family}:{transitions}:{difficulty}")
    cases = []
    seen = set()
    while len(cases) < count:
        case = make(family, rng, transitions, difficulty)
        if case is None or case["lineage"] in seen:
            continue
        seen.add(case["lineage"])
        cases.append(case)
    return cases
