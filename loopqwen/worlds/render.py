"""Render a typed world instance as text.

Training renderings (table, work order, report) share a canonical data layout.
The natural held-out rendering is authored separately with different wording,
topics, ordering and irrelevant edits, and is never used for fitting.
"""

from __future__ import annotations

CONDITION_WORDS = ("cold", "rush", "fragile", "standard")


def _routing_rows(instance):
    labels = instance["nodes"]
    return [
        f"{labels[edge['from']]} | {CONDITION_WORDS[edge['on']]} -> {labels[edge['to']]}"
        for edge in instance["edges"]
    ]


def _routing_legs(instance):
    return ", ".join(CONDITION_WORDS[index] for index in instance["moves"])


def _ledger_rows(instance):
    return [
        f"{item['name']} | {item['stock']} | ${item['price']}"
        for item in instance["items"]
    ]


def _ledger_ops(instance):
    lines = []
    for index, move in enumerate(instance["moves"], start=1):
        item = instance["items"][move["item"]]["name"]
        if move["kind"] == "receive":
            lines.append(f"{index}. receive {move['value']} {item}")
        elif move["kind"] == "ship":
            lines.append(f"{index}. ship {move['value']} {item}")
        elif move["kind"] == "discount":
            lines.append(f"{index}. apply a {move['value']}% discount to {item}")
        else:
            lines.append(f"{index}. split the {item} stock into {move['value']} equal parts")
    return lines


def _power_rows(instance):
    return [
        f"{entity['name']} | {entity['capacity']} | {entity['demand']}"
        for entity in instance["entities"]
    ]


def _power_ops(instance):
    names = [entity["name"] for entity in instance["entities"]]
    lines = []
    for index, move in enumerate(instance["moves"], start=1):
        if move["kind"] == "assign":
            lines.append(f"{index}. assign {move['amount']} units to {names[move['from']]}")
        elif move["kind"] == "shift":
            lines.append(
                f"{index}. move {move['amount']} units from {names[move['from']]} "
                f"to {names[move['to']]}"
            )
        else:
            lines.append(f"{index}. verify the allocation")
    return lines


def expected(instance, endpoint, query=None):
    family = instance["family"]
    if family == "routing":
        return endpoint["label"]
    if family == "ledger":
        return f"stock={endpoint['stock'][query]}; total={endpoint['total']}"
    if endpoint["feasible"]:
        names = [entity["name"] for entity in instance["entities"]]
        parts = ", ".join(
            f"{names[index]}={endpoint['allocation'][index]}" for index in range(4)
        )
        return f"FEASIBLE {parts}"
    return "INFEASIBLE"


def format_line(family, instance):
    if family == "routing":
        return "FINAL: <node label>"
    if family == "ledger":
        item = instance["items"][instance["query"]]["name"]
        return f"FINAL: stock=<number of {item}>; total=<total ledger value>"
    names = [entity["name"] for entity in instance["entities"]]
    return (
        "FINAL: FEASIBLE " + ", ".join(f"{name}=<units>" for name in names)
        + "  (or FINAL: INFEASIBLE)"
    )


def render(case, style="table", *, probe=True, missing=False):
    instance = case["instance"]
    family = case["family"]
    if style == "table":
        body = _table(instance, family, missing)
    elif style == "work_order":
        body = _work_order(instance, family, missing)
    elif style == "report":
        body = _report(instance, family, missing)
    elif style == "natural":
        return _natural(case, probe=probe, missing=missing)
    else:
        raise ValueError(style)
    answer = expected(instance, case["endpoint"], instance.get("query"))
    if missing:
        answer = "UNANSWERABLE"
    if probe and not missing:
        body += "\n\nEnd with exactly one line: " + format_line(family, instance)
    return {
        "prompt": body,
        "expected": answer,
        "style": style,
        "missing": missing,
        "probe": probe,
    }


def _table(instance, family, missing):
    if family == "routing":
        return (
            "Conditional routing table. Each row is node | condition -> next node.\n"
            + "\n".join(_routing_rows(instance))
            + f"\n\nStart at {instance['nodes'][instance['start']]}.\n"
            + f"Apply these legs in order: {_routing_legs(instance)}.\n"
            + "Which node is reached after the last leg?"
        )
    if family == "ledger":
        query = instance["query"]
        line = (
            "Item ledger. Each row is item | stock | unit price.\n"
            + "\n".join(_ledger_rows(instance))
            + "\n\nOperations, in order:\n"
            + "\n".join(_ledger_ops(instance))
        )
        if missing:
            item = instance["items"][query]["name"]
            line = line.replace(f"{item} |", "(price unavailable) |", 1)
        return (
            line
            + "\n\nAfter the operations, what is the remaining stock of "
            + f"{instance['items'][query]['name']} and the total ledger value?"
        )
    return (
        "Power allocation. Each row is entity | capacity | demand.\n"
        + "\n".join(_power_rows(instance))
        + "\n\nOperations, in order:\n"
        + "\n".join(_power_ops(instance))
        + "\n\nAfter the last operation, is the allocation feasible? "
        + "If it is, give every entity's allocation."
    )


def _work_order(instance, family, missing):
    if family == "routing":
        rows = "\n".join(_routing_rows(instance))
        return (
            "WORK ORDER 4471 - depot routing\n"
            "Follow the link table exactly. Do not use any other condition.\n\n"
            f"{rows}\n\n"
            f"Start: {instance['nodes'][instance['start']]}\n"
            f"Legs: {_routing_legs(instance)}\n"
            "Report the final node."
        )
    if family == "ledger":
        item = instance["items"][instance["query"]]["name"]
        rows = "\n".join(_ledger_rows(instance))
        if missing:
            rows = rows.replace(f"\n{item} |", "\n(unit price missing) |")
        return (
            "WORK ORDER 2219 - parts ledger\n"
            "Apply the operations in the numbered order. Do not reorder them.\n\n"
            f"{rows}\n\n"
            + "\n".join(_ledger_ops(instance))
            + f"\n\nClose the order with the remaining {item} stock and the total value."
        )
    names = [entity["name"] for entity in instance["entities"]]
    return (
        "WORK ORDER 8802 - allocation check\n"
        "Apply the operations in order and then report the verified state.\n\n"
        + "\n".join(_power_rows(instance))
        + "\n\n"
        + "\n".join(_power_ops(instance))
        + "\n\nState whether the allocation is feasible and give all four allocations."
        + f" Entities: {', '.join(names)}."
    )


def _report(instance, family, missing):
    if family == "routing":
        rows = "; ".join(_routing_rows(instance))
        return (
            "SHIFT REPORT. The night supervisor recorded the conditional links below "
            "after the network was rewired. An unrelated maintenance note says the "
            "loading bay lights were replaced.\n\n"
            f"Links: {rows}.\n"
            f"The parcel entered at {instance['nodes'][instance['start']]} and was "
            f"sent through the legs {_routing_legs(instance)} in that order.\n"
            "The morning desk needs the node where the parcel finished."
        )
    if family == "ledger":
        item = instance["items"][instance["query"]]["name"]
        rows = "; ".join(_ledger_rows(instance))
        if missing:
            rows = rows.replace(f"{item} |", "(missing) |", 1)
        return (
            "LEDGER REPORT. The counter was recounted twice. A coffee stain hides one "
            "line in some copies of this report. The recorded starting state is:\n"
            f"{rows}.\n"
            "The clerk then performed these operations in this order: "
            + "; ".join(_ledger_ops(instance))
            + f".\nThe closing report must state the remaining {item} stock and the "
            "total value of the ledger."
        )
    names = [entity["name"] for entity in instance["entities"]]
    return (
        "DISPATCH REPORT. The grid controller logged capacities and demand before the "
        "evening changeover. A weather note is irrelevant to the allocation.\n\n"
        "Capacities and demand: " + "; ".join(_power_rows(instance)) + ".\n"
        "The controller then acted in this order: "
        + "; ".join(_power_ops(instance))
        + ".\nReport whether the final allocation is feasible and list the allocation "
        f"for {', '.join(names)}."
    )


def _natural(case, *, probe=True, missing=False):
    """Independently authored wording and topics; never used for fitting."""
    instance = case["instance"]
    family = case["family"]
    if family == "routing":
        rows = "\n".join(_routing_rows(instance))
        text = (
            "CONVEYOR LOG - SORTING SHED 3\n"
            "The shed uses a divert table. Each line means: current bay | parcel tag "
            "-> next bay. Tags are not sorted.\n"
            f"{rows}\n\n"
            "A parcel was placed in bay {start} and the scanner read the tags {legs} "
            "one after another. The shift lead also mentions that the roller bearings "
            "were greased at 06:10, which does not change the divert table.\n"
            "Where did the parcel end up?"
        ).format(
            start=instance["nodes"][instance["start"]],
            legs=_routing_legs(instance),
        )
        answer = expected(instance, case["endpoint"])
    elif family == "ledger":
        query = instance["query"]
        rows = "\n".join(_ledger_rows(instance))
        if missing:
            item = instance["items"][query]["name"]
            rows = rows.replace(f"{item} |", "(price not recorded) |", 1)
        text = (
            "SPARE-PARTS AUDIT - BENCH 2\n"
            "The bench count is written as part | on hand | price each.\n"
            f"{rows}\n\n"
            "The fitter then worked through the bench in this exact order:\n"
            + "\n".join(_ledger_ops(instance))
            + f"\n\nA note about a missing torque wrench is unrelated. The audit sheet "
            f"needs the {instance['items'][query]['name']} count and the value of the "
            "whole bench at the end."
        )
        answer = expected(instance, case["endpoint"], query)
        if missing:
            answer = "UNANSWERABLE"
    else:
        text = (
            "SUBSTATION LOG - RING 4\n"
            "The ring has four feeds. Each feed is listed as name | capacity | target.\n"
            + "\n".join(_power_rows(instance))
            + "\n\nThe operator's actions, in order:\n"
            + "\n".join(_power_ops(instance))
            + "\n\nA line about a scheduled cable inspection is irrelevant. Did the "
            "ring finish balanced? If it did, report each feed's load; if not, say it "
            "did not balance."
        )
        answer = expected(instance, case["endpoint"])
        if missing:
            answer = "UNANSWERABLE"
    if probe and not missing:
        body = text + "\n\nEnd with exactly one line: " + format_line(family, instance)
    else:
        body = text
    return {
        "prompt": body,
        "expected": answer,
        "style": "natural",
        "missing": missing,
        "probe": probe,
    }
