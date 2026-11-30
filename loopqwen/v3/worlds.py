"""Deterministic v3 task families with two independent exact-arithmetic references.

Two families, both integer only:

``routing``
    A labelled graph with conditional edges. The task walks it one move at a time.
    Structural templates decide how edges are laid out; whole templates are held
    out of fitting so a win cannot come from memorising a graph shape.

``ledger``
    Three parts with a quantity and a unit price plus an ordered operation log.
    Operations are line-level (receive, ship, customer return, transfer, reprice,
    line discount) or total-level (percentage discount, percentage fee). Line
    changes recompute the running total from the lines; total-level changes fold
    onto it in the order they appear, so ordering genuinely changes the endpoint.

``execute`` is the imperative reference. ``execute_alt`` is a second, separately
written functional fold used only as a differential check. ``cross`` asserts the
two agree and returns the recorded trajectory.

Generation never uses a model and never uses randomness at scoring time.
"""

from __future__ import annotations

import hashlib
import json
import random

FAMILIES = ("routing", "ledger")

CONDITION_WORDS = ("cold", "rush", "fragile", "standard")
ROUTING_LABELS = tuple("ABCDEFGHIJKLMNOP")
ROUTING_TEMPLATES = ("chain", "hub", "mesh", "ring")
LEDGER_ITEMS = (
    "bolt", "crate", "gasket", "hinge", "lamp", "motor",
    "nut", "panel", "roller", "seal", "shaft", "valve",
)
LEDGER_TEMPLATES = ("flat", "discount", "transfer")

MAX_TRANSITIONS = 6
MAX_STOCK = 40
MIN_PRICE, MAX_PRICE = 1, 20

# Total-level percentage operations. Kept small so the fold stays exact and the
# endpoint stays inside a two-digit range that a short natural answer can hold.
DISCOUNT_PCTS = (10, 20, 25)
FEE_PCTS = (5, 10)


class WorldError(ValueError):
    def __init__(self, code, detail):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")

    def as_json(self):
        return {"ok": False, "error": self.code, "detail": self.detail}


def stable(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def lineage_of(instance):
    """Identity of the underlying *case*: world plus the full operation program.

    The presentation-only ``order`` field is excluded, so a reordered rendering of
    the same case keeps its lineage. Two cases that share a world but differ in any
    move are different lineages.
    """
    body = {k: v for k, v in instance.items() if k != "order"}
    return stable({"family": instance["family"], "case": body})


def world_of(instance):
    """The world without its operation program or presentation order."""
    body = {k: v for k, v in instance.items() if k not in ("moves", "order", "query")}
    return stable({"family": instance["family"], "world": body})


def reorder(instance, rng):
    """Presentation-only variant: permute the order the evidence is listed in.

    Returns ``None`` when no distinct presentation exists (the ledger lists its
    starting lines positionally, and a routing permutation can equal the default),
    so a caller can never mistake a no-op for a variant.
    """
    if instance["family"] != "routing":
        return None
    nodes = sorted({e["from"] for e in instance["edges"]})
    current = instance.get("order") or nodes
    for _attempt in range(30):
        shuffled = list(nodes)
        rng.shuffle(shuffled)
        if shuffled != list(current):
            return {**instance, "order": shuffled}
    return None


# --------------------------------------------------------------------- routing
def _routing_edges(rng, template, nodes, transitions, distractors):
    """Lay out conditional edges under one structural template."""
    labels = list(ROUTING_LABELS[:nodes])
    rng.shuffle(labels)
    start = rng.randrange(nodes)
    edges = {}
    used = set()
    path = [start]
    node = start
    if template == "hub":
        hub = nodes - 1
    else:
        hub = None
    for _ in range(transitions):
        condition = rng.randrange(4)
        for bump in range(4):
            if (node, (condition + bump) % 4) not in used:
                condition = (condition + bump) % 4
                break
        if template == "ring":
            candidates = [(node + 1) % nodes]
        elif template == "chain":
            candidates = [n for n in (node + 1, node + 2) if n < nodes] or [0]
        elif template == "hub":
            candidates = [hub] if node != hub else [n for n in range(nodes) if n != hub]
        else:
            candidates = [n for n in range(nodes) if n != node]
        candidates = [c for c in candidates if c != node] or [n for n in range(nodes) if n != node]
        target = rng.choice(candidates)
        edges[node, condition] = target
        used.add((node, condition))
        node = target
        path.append(node)
    for _ in range(distractors):
        for _attempt in range(20):
            source = rng.randrange(nodes)
            condition = rng.randrange(4)
            if (source, condition) in used:
                continue
            if template == "ring":
                target = (source + 1) % nodes
            elif template == "chain":
                target = min(source + 1, nodes - 1)
            else:
                target = rng.randrange(nodes)
            if target == source:
                continue
            edges[source, condition] = target
            used.add((source, condition))
            break
    return {
        "family": "routing",
        "template": template,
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
                if source == path[i] and target == path[i + 1]
            )
            for i in range(transitions)
        ],
    }


# ---------------------------------------------------------------------- ledger
def _ledger(rng, template, transitions):
    names = rng.sample(LEDGER_ITEMS, 3)
    stock = [rng.randrange(0, 5) for _ in range(3)]
    price = [rng.randrange(2, 6) for _ in range(3)]
    trial = {
        "family": "ledger",
        "template": template,
        "items": [
            {"name": names[i], "stock": stock[i], "price": price[i]}
            for i in range(3)
        ],
        "moves": [],
    }
    kinds = {
        "flat": ("receive", "ship", "reprice", "line_discount"),
        "discount": ("receive", "ship", "total_discount", "total_fee", "reprice"),
        "transfer": ("transfer", "receive", "ship", "line_discount"),
    }[template]
    for step in range(transitions):
        placed = False
        for _attempt in range(60):
            kind = kinds[(step + rng.randrange(len(kinds))) % len(kinds)]
            move = _propose(rng, kind, trial, step)
            if move is None:
                continue
            trial["moves"] = [*trial["moves"], move]
            if execute(trial)["ok"]:
                trial["moves"][-1] = move
                placed = True
                break
            trial["moves"] = trial["moves"][:-1]
        if not placed:
            return None
    query = trial["moves"][-1].get("item", 0)
    trial["query"] = query
    return trial


def _propose(rng, kind, trial, step):
    if kind == "total_discount":
        return {"kind": "total_discount", "value": rng.choice(DISCOUNT_PCTS)}
    if kind == "total_fee":
        return {"kind": "total_fee", "value": rng.choice(FEE_PCTS)}
    if kind == "transfer":
        source = rng.randrange(3)
        target = rng.choice([i for i in range(3) if i != source])
        return {"kind": "transfer", "item": source, "to": target, "value": rng.randint(1, 2)}
    item = rng.randrange(3)
    if kind == "receive":
        return {"kind": "receive", "item": item, "value": rng.randint(1, 3)}
    if kind == "ship":
        return {"kind": "ship", "item": item, "value": rng.randint(1, 2)}
    if kind == "reprice":
        return {"kind": "reprice", "item": item, "value": rng.randint(2, 6)}
    if kind == "line_discount":
        return {"kind": "line_discount", "item": item, "value": rng.choice((10, 20))}
    raise WorldError("E_SCHEMA", f"unknown ledger kind {kind}")


# ------------------------------------------------------------- reference #1
def routing(instance):
    nodes = instance["nodes"]
    if not 2 <= len(nodes) <= 16:
        raise WorldError("E_SCHEMA", "routing node count")
    if len(set(nodes)) != len(nodes):
        raise WorldError("E_SCHEMA", "duplicate node label")
    edges = {}
    for edge in instance["edges"]:
        key = (edge["from"], edge["on"])
        if key in edges:
            raise WorldError("E_SCHEMA", "duplicate conditional edge")
        if not 0 <= edge["from"] < len(nodes) or not 0 <= edge["to"] < len(nodes):
            raise WorldError("E_RANGE", "edge endpoint")
        if not 0 <= edge["on"] <= 3:
            raise WorldError("E_RANGE", "edge condition")
        edges[key] = edge["to"]
    start = instance["start"]
    if not 0 <= start < len(nodes):
        raise WorldError("E_RANGE", "start node")
    moves = instance["moves"]
    if not 1 <= len(moves) <= MAX_TRANSITIONS:
        raise WorldError("E_BUDGET", "transition count")
    node = start
    states = []
    for leg in moves:
        if not isinstance(leg, int) or not 0 <= leg <= 3:
            raise WorldError("E_SCHEMA", "leg condition")
        if (node, leg) not in edges:
            raise WorldError("E_ILLEGAL", "no legal edge")
        node = edges[node, leg]
        states.append({"node": node, "label": nodes[node]})
    return {
        "ok": True,
        "family": "routing",
        "states": states,
        "endpoint": {"node": node, "label": nodes[node]},
        "transitions": len(moves),
    }


def _fold_total(subtotal, ops):
    """Fold total-level percentage operations onto a subtotal, in order."""
    value = subtotal
    for kind, pct in ops:
        if kind == "total_discount":
            value = value * (100 - pct) // 100
        elif kind == "total_fee":
            value = value + value * pct // 100
        else:  # pragma: no cover - guarded by the schema check
            raise WorldError("E_SCHEMA", "total fold")
    return value


def ledger(instance):
    items = instance["items"]
    if len(items) != 3:
        raise WorldError("E_SCHEMA", "ledger items")
    names = [item["name"] for item in items]
    if len(set(names)) != 3 or any(not n for n in names):
        raise WorldError("E_SCHEMA", "ledger names")
    stock = [int(item["stock"]) for item in items]
    price = [int(item["price"]) for item in items]
    for i in range(3):
        if not 0 <= stock[i] <= MAX_STOCK:
            raise WorldError("E_RANGE", "ledger stock")
        if not MIN_PRICE <= price[i] <= MAX_PRICE:
            raise WorldError("E_RANGE", "ledger price")
    moves = instance["moves"]
    if not 1 <= len(moves) <= MAX_TRANSITIONS:
        raise WorldError("E_BUDGET", "transition count")

    total_ops = []
    states = []
    for move in moves:
        kind = move["kind"]
        value = int(move.get("value", 0))
        if kind in ("receive", "ship", "reprice", "line_discount", "transfer"):
            item = move.get("item")
            if not isinstance(item, int) or not 0 <= item <= 2:
                raise WorldError("E_RANGE", "ledger item index")
        if kind == "receive":
            if not 1 <= value <= 5:
                raise WorldError("E_RANGE", "receive value")
            stock[item] += value
            if stock[item] > MAX_STOCK:
                raise WorldError("E_RANGE", "receive cap")
        elif kind == "ship":
            if not 1 <= value <= 5:
                raise WorldError("E_RANGE", "ship value")
            if stock[item] < value:
                raise WorldError("E_ILLEGAL", "ship stock")
            stock[item] -= value
        elif kind == "transfer":
            target = move.get("to")
            if not isinstance(target, int) or not 0 <= target <= 2 or target == item:
                raise WorldError("E_RANGE", "transfer target")
            if not 1 <= value <= 5:
                raise WorldError("E_RANGE", "transfer value")
            if stock[item] < value:
                raise WorldError("E_ILLEGAL", "transfer stock")
            if stock[target] + value > MAX_STOCK:
                raise WorldError("E_RANGE", "transfer cap")
            stock[item] -= value
            stock[target] += value
        elif kind == "reprice":
            if not MIN_PRICE <= value <= MAX_PRICE:
                raise WorldError("E_RANGE", "reprice value")
            price[item] = value
        elif kind == "line_discount":
            if value not in (10, 20, 25):
                raise WorldError("E_RANGE", "line discount")
            price[item] = price[item] * (100 - value) // 100
            if price[item] < MIN_PRICE:
                raise WorldError("E_RANGE", "discounted price")
        elif kind == "total_discount":
            if value not in DISCOUNT_PCTS:
                raise WorldError("E_RANGE", "total discount")
            total_ops.append((kind, value))
        elif kind == "total_fee":
            if value not in FEE_PCTS:
                raise WorldError("E_RANGE", "total fee")
            total_ops.append((kind, value))
        else:
            raise WorldError("E_SCHEMA", "ledger operation")
        subtotal = sum(stock[i] * price[i] for i in range(3))
        total = _fold_total(subtotal, total_ops)
        states.append(
            {"stock": list(stock), "price": list(price), "total": total}
        )
    subtotal = sum(stock[i] * price[i] for i in range(3))
    return {
        "ok": True,
        "family": "ledger",
        "states": states,
        "endpoint": {
            "stock": list(stock),
            "price": list(price),
            "subtotal": subtotal,
            "total": _fold_total(subtotal, total_ops),
        },
        "transitions": len(moves),
    }


def execute(instance):
    try:
        if instance["family"] == "routing":
            return routing(instance)
        if instance["family"] == "ledger":
            return ledger(instance)
        raise WorldError("E_SCHEMA", "family")
    except WorldError as error:
        return error.as_json()


# ------------------------------------------------------------- reference #2
def execute_alt(instance):
    """A second implementation written as a functional fold over immutable rows.

    Deliberately structured differently from :func:`execute` so that a shared
    mistake is unlikely. Used only by :func:`cross`.
    """
    if instance.get("family") == "routing":
        index = {
            (e["from"], e["on"]): e["to"] for e in instance.get("edges", [])
        }
        cursor = instance.get("start", -1)
        trail = []
        for leg in instance.get("moves", []):
            nxt = index.get((cursor, leg))
            if nxt is None:
                return {"ok": False, "error": "E_ILLEGAL", "detail": "no legal edge"}
            cursor = nxt
            trail.append({"node": cursor, "label": instance["nodes"][cursor]})
        return {
            "ok": True,
            "family": "routing",
            "states": trail,
            "endpoint": {
                "node": cursor,
                "label": instance["nodes"][cursor],
            },
            "transitions": len(instance.get("moves", [])),
        }
    if instance.get("family") != "ledger":
        return {"ok": False, "error": "E_SCHEMA", "detail": "family"}

    rows = [
        {"quantity": int(i["stock"]), "unit": int(i["price"])}
        for i in instance["items"]
    ]
    mults = []  # (numerator, denominator) applied to the subtotal, in order
    trail = []
    for move in instance["moves"]:
        kind = move["kind"]
        if kind in ("total_discount", "total_fee"):
            pct = int(move["value"])
            if kind == "total_discount":
                mults.append((100 - pct, 100))
            else:
                mults.append((100 + pct, 100))
        else:
            slot = int(move["item"])
            if kind == "receive":
                rows[slot]["quantity"] += int(move["value"])
            elif kind == "ship":
                rows[slot]["quantity"] -= int(move["value"])
            elif kind == "transfer":
                rows[slot]["quantity"] -= int(move["value"])
                rows[int(move["to"])]["quantity"] += int(move["value"])
            elif kind == "reprice":
                rows[slot]["unit"] = int(move["value"])
            elif kind == "line_discount":
                rows[slot]["unit"] = (
                    rows[slot]["unit"] * (100 - int(move["value"])) // 100
                )
            else:  # pragma: no cover
                return {"ok": False, "error": "E_SCHEMA", "detail": "operation"}
        subtotal = sum(r["quantity"] * r["unit"] for r in rows)
        # Integer floor at each application, matching reference #1 exactly.
        running = subtotal
        for num, den in mults:
            step = running * num
            sign = -1 if step < 0 else 1
            running = sign * (abs(step) // den)
        trail.append(
            {
                "stock": [r["quantity"] for r in rows],
                "price": [r["unit"] for r in rows],
                "total": running,
            }
        )
    subtotal = sum(r["quantity"] * r["unit"] for r in rows)
    total = subtotal
    for num, den in mults:
        step = total * num
        sign = -1 if step < 0 else 1
        total = sign * (abs(step) // den)
    return {
        "ok": True,
        "family": "ledger",
        "states": trail,
        "endpoint": {
            "stock": [r["quantity"] for r in rows],
            "price": [r["unit"] for r in rows],
            "subtotal": subtotal,
            "total": total,
        },
        "transitions": len(instance["moves"]),
    }


def cross(instance):
    """Run both references and refuse to return anything they disagree on.

    Reference #1 owns the legality decision (it validates ranges and bounds).
    Reference #2 deliberately omits validation, so it is only compared on the
    trajectories both accept.
    """
    primary = execute(instance)
    second = execute_alt(instance)
    if primary.get("ok") and second.get("ok"):
        if primary["states"] != second["states"]:
            raise WorldError("E_DIVERGENCE", "reference disagreement on states")
        if primary["endpoint"] != second["endpoint"]:
            raise WorldError("E_DIVERGENCE", "reference disagreement on endpoint")
    return primary


# ---------------------------------------------------------------- generation
def make(family, rng, transitions, template=None, difficulty=1):
    if family == "routing":
        template = template or rng.choice(ROUTING_TEMPLATES)
        nodes = min(6 + 2 * difficulty, 16)
        instance = _routing_edges(
            rng, template, nodes, transitions, distractors=2 + difficulty
        )
    elif family == "ledger":
        template = template or rng.choice(LEDGER_TEMPLATES)
        instance = _ledger(rng, template, transitions)
        if instance is None:
            return None
    else:
        raise ValueError(family)
    result = cross(instance)
    if not result["ok"]:
        return None
    return {
        "instance": instance,
        "lineage": lineage_of(instance),
        "template": instance["template"],
        "transitions": transitions,
        "family": family,
        "states": result["states"],
        "endpoint": result["endpoint"],
    }


def generate(family, count, *, seed, transitions, templates=None):
    rng = random.Random(f"{seed}:{family}:{transitions}")
    pool = templates or (
        ROUTING_TEMPLATES if family == "routing" else LEDGER_TEMPLATES
    )
    cases = []
    seen = set()
    guard = 0
    while len(cases) < count and guard < count * 400:
        guard += 1
        case = make(family, rng, transitions, rng.choice(pool))
        if case is None or case["lineage"] in seen:
            continue
        seen.add(case["lineage"])
        cases.append(case)
    if len(cases) < count:
        raise WorldError("E_BUDGET", f"only {len(cases)} of {count} {family} cases")
    return cases


# ------------------------------------------------------------------ answers
def item_names(instance):
    return [item["name"] for item in instance["items"]]


def gold_answer(family, instance, endpoint):
    if family == "routing":
        return f"FINAL: {endpoint['label']}"
    names = item_names(instance)
    lines = ", ".join(
        f"{names[i]}={endpoint['stock'][i]}@{endpoint['price'][i]}"
        for i in range(3)
    )
    return f"FINAL: {lines}, total={endpoint['total']}"


def gold_fields(family, instance, state):
    """The typed field vector a state readout is supervised against."""
    if family == "routing":
        return {"node": state["label"]}
    return {
        "stock": [int(v) for v in state["stock"]],
        "price": [int(v) for v in state["price"]],
        "total": int(state["total"]),
    }
