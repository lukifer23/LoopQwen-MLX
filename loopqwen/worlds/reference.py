"""Independent Python execution of the three v2.1 worlds.

Written separately from the Rust module so the differential suite compares two
implementations rather than one implementation with two entry points. Integer
state only. Raises ``WorldError`` with the same typed codes as the guest.
"""

from __future__ import annotations


class WorldError(ValueError):
    def __init__(self, code, detail):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")

    def as_json(self):
        return {"ok": False, "error": self.code, "detail": self.detail}


# ----------------------------------------------------------------- routing
def routing(instance):
    nodes = instance["nodes"]
    if not 2 <= len(nodes) <= 16 or any(not isinstance(n, str) or not n for n in nodes):
        raise WorldError("E_SCHEMA", "routing nodes")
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
    if not 1 <= len(moves) <= 6:
        raise WorldError("E_BUDGET", "transition count")
    node = start
    states = []
    for leg in moves:
        if not isinstance(leg, int) or not 0 <= leg <= 3:
            raise WorldError("E_SCHEMA", "leg condition")
        try:
            node = edges[node, leg]
        except KeyError:
            raise WorldError("E_ILLEGAL", "no legal edge") from None
        states.append({"node": node})
    return {
        "ok": True,
        "family": "routing",
        "states": states,
        "endpoint": {"node": node, "label": nodes[node]},
        "transitions": len(moves),
    }


# ------------------------------------------------------------------ ledger
def ledger(instance):
    items = instance["items"]
    if len(items) != 3:
        raise WorldError("E_SCHEMA", "ledger items")
    names = [item["name"] for item in items]
    if len(set(names)) != 3 or any(not n for n in names):
        raise WorldError("E_SCHEMA", "ledger names")
    stock = [int(item["stock"]) for item in items]
    price = [int(item["price"]) for item in items]
    for index in range(3):
        if not 0 <= stock[index] <= 40 or not 1 <= price[index] <= 20:
            raise WorldError("E_RANGE", "ledger starting values")
    moves = instance["moves"]
    if not 1 <= len(moves) <= 6:
        raise WorldError("E_BUDGET", "transition count")
    states = []
    for move in moves:
        kind = move["kind"]
        item = move["item"]
        value = int(move["value"])
        if not 0 <= item <= 2:
            raise WorldError("E_RANGE", "ledger item index")
        if kind == "receive":
            if stock[item] + value > 40:
                raise WorldError("E_RANGE", "receive cap")
            stock[item] += value
        elif kind == "ship":
            if stock[item] < value:
                raise WorldError("E_ILLEGAL", "ship stock")
            stock[item] -= value
        elif kind == "discount":
            if value not in (10, 20, 25, 50):
                raise WorldError("E_RANGE", "discount")
            price[item] = price[item] * (100 - value) // 100
            if price[item] < 1:
                raise WorldError("E_RANGE", "discount price")
        elif kind == "split":
            if not 2 <= value <= 4:
                raise WorldError("E_RANGE", "split branches")
            if stock[item] % value:
                raise WorldError("E_ILLEGAL", "split exactness")
            stock[item] //= value
        else:
            raise WorldError("E_SCHEMA", "ledger operation")
        total = sum(stock[i] * price[i] for i in range(3))
        states.append({"stock": list(stock), "price": list(price), "total": total})
    return {
        "ok": True,
        "family": "ledger",
        "states": states,
        "endpoint": {
            "stock": stock,
            "price": price,
            "total": sum(stock[i] * price[i] for i in range(3)),
        },
        "transitions": len(moves),
    }


# ------------------------------------------------------------------- power
def _power_ok(allocation, capacity, demand, unassigned):
    if unassigned != 0:
        return False
    for index in range(4):
        if allocation[index] != demand[index]:
            return False
        if allocation[index] > capacity[index]:
            return False
    return True


def power(instance):
    entities = instance["entities"]
    if len(entities) != 4:
        raise WorldError("E_SCHEMA", "power entities")
    names = [entity["name"] for entity in entities]
    if len(set(names)) != 4 or any(not n for n in names):
        raise WorldError("E_SCHEMA", "power names")
    capacity = [int(entity["capacity"]) for entity in entities]
    demand = [int(entity["demand"]) for entity in entities]
    for index in range(4):
        if not 0 <= capacity[index] <= 20 or not 0 <= demand[index] <= 10:
            raise WorldError("E_RANGE", "power bounds")
        if demand[index] > capacity[index]:
            raise WorldError("E_RANGE", "power demand over capacity")
    moves = instance["moves"]
    if not 1 <= len(moves) <= 6:
        raise WorldError("E_BUDGET", "transition count")
    allocation = [0, 0, 0, 0]
    unassigned = sum(demand)
    states = []
    for move in moves:
        kind = move["kind"]
        source = int(move["from"])
        target = int(move["to"])
        amount = int(move["amount"])
        if not 0 <= source <= 3 or not 0 <= target <= 3:
            raise WorldError("E_RANGE", "power index")
        if kind == "assign":
            if amount <= 0 or allocation[source] + amount > demand[source]:
                raise WorldError("E_ILLEGAL", "assign over demand")
            if allocation[source] + amount > capacity[source]:
                raise WorldError("E_ILLEGAL", "assign over capacity")
            if unassigned < amount:
                raise WorldError("E_ILLEGAL", "assign over unassigned")
            allocation[source] += amount
            unassigned -= amount
        elif kind == "shift":
            if amount <= 0 or source == target:
                raise WorldError("E_ILLEGAL", "shift arguments")
            if allocation[source] < amount:
                raise WorldError("E_ILLEGAL", "shift source")
            if allocation[target] + amount > capacity[target]:
                raise WorldError("E_ILLEGAL", "shift target")
            allocation[source] -= amount
            allocation[target] += amount
        elif kind == "verify":
            pass
        else:
            raise WorldError("E_SCHEMA", "power operation")
        states.append(
            {
                "allocation": list(allocation),
                "unassigned": unassigned,
                "feasible": _power_ok(allocation, capacity, demand, unassigned),
            }
        )
    return {
        "ok": True,
        "family": "power",
        "states": states,
        "endpoint": {
            "allocation": allocation,
            "unassigned": unassigned,
            "feasible": _power_ok(allocation, capacity, demand, unassigned),
        },
        "transitions": len(moves),
    }


def execute(instance):
    try:
        family = instance.get("family")
        if family == "routing":
            return routing(instance)
        if family == "ledger":
            return ledger(instance)
        if family == "power":
            return power(instance)
        raise WorldError("E_SCHEMA", "unknown family")
    except WorldError as error:
        return error.as_json()
    except (KeyError, TypeError, IndexError) as error:
        return {"ok": False, "error": "E_SCHEMA", "detail": repr(error)}
