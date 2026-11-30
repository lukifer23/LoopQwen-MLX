"""Plain-English renderings of the v3 worlds.

Every rendering is generated from the typed instance and never from the model.
Two styles exist: ``work_order`` is the default natural phrasing used for fitting
and scoring, ``ledger_table`` is a terser structured variant used only to widen
surface diversity in the training pool. Both carry exactly the evidence needed
and no gold state.
"""

from __future__ import annotations

from . import worlds

STYLES = ("work_order", "compact", "chatty")


def _chatty(instance):
    """A held-out wording of the same evidence. Never used for fitting."""
    if instance["family"] == "routing":
        labels = instance["nodes"]
        present = instance.get("order") or sorted(
        {e["from"] for e in instance["edges"]}
    )
        rules = []
        for index in present:
            rows = sorted(
                (e for e in instance["edges"] if e["from"] == index),
                key=lambda e: e["on"],
            )
            clauses = [
                f"when it is {worlds.CONDITION_WORDS[e['on']]} it ends up at "
                f"{labels[e['to']]}"
                for e in rows
            ]
            rules.append(f"From {labels[index]}, " + "; ".join(clauses) + ".")
        moves = instance["moves"]
        return (
            "Shipping note. A part enters the line and is handed station to "
            "station using the routing rules below.\n\n"
            + " ".join(rules)
            + f"\n\nThe part enters at {labels[instance['start']]}. It is handled "
            + f"{len(moves)} times, taking the "
            + ", then the ".join(worlds.CONDITION_WORDS[m] for m in moves)
            + " rule each time.\n\n"
            "Where does it come out? Finish with a line reading "
            "FINAL: <station label>\n\nAnswer:\n"
        )
    names = worlds.item_names(instance)
    starts = "; ".join(
        f"{item['name']} is {item['stock']} at ${item['price']} apiece"
        for item in instance["items"]
    )
    ops = "\n".join(
        _op_line(i, m, names) for i, m in enumerate(instance["moves"], start=1)
    )
    return (
        "Inventory sheet for three parts. On the shelf right now: "
        f"{starts}.\n\nEvents, handled one after another:\n{ops}\n\n"
        "Value the sheet as the sum of quantity times unit price. Any percentage "
        "change to the total lands on the running total in the order written and "
        "rounds down to whole dollars; a change to a part revalues the sheet from "
        "its lines.\n\n"
        "Give the ending quantities, unit prices and total. Finish with a line "
        "reading FINAL: <part>=<qty>@<price>, <part>=<qty>@<price>, "
        "<part>=<qty>@<price>, total=<total>\n\nAnswer:\n"
    )


def _condition_sentence(instance, node_index, order):
    labels = instance["nodes"]
    rows = [
        e for e in instance["edges"] if e["from"] == node_index
    ]
    rows.sort(key=lambda e: e["on"])
    parts = [
        f"if the condition is {worlds.CONDITION_WORDS[e['on']]} go to {labels[e['to']]}"
        for e in rows
    ]
    return f"From {labels[node_index]}: " + "; ".join(parts) + "."


def routing(instance, style="work_order"):
    labels = instance["nodes"]
    nodes = len(labels)
    if style == "compact":
        lines = [
            f"{labels[e['from']]} | {worlds.CONDITION_WORDS[e['on']]} | {labels[e['to']]}"
            for e in sorted(instance["edges"], key=lambda e: (e["from"], e["on"]))
        ]
        prompt = (
            f"Routing table, {nodes} stations. Columns are from, condition, to.\n"
            + "\n".join(lines)
            + f"\nStart: {labels[instance['start']]}.\n"
            + "Moves: "
            + ", ".join(worlds.CONDITION_WORDS[m] for m in instance["moves"])
            + ".\nLast line: FINAL: <station>\nAnswer:\n"
        )
        return prompt
    present = instance.get("order") or sorted(
        {e["from"] for e in instance["edges"]}
    )
    body = "\n".join(
        _condition_sentence(instance, index, None) for index in present
    )
    moves = instance["moves"]
    if len(moves) == 1:
        sequence = f"Follow one move: {worlds.CONDITION_WORDS[moves[0]]}."
    else:
        sequence = (
            f"Follow {len(moves)} moves, in this order: "
            + ", then ".join(worlds.CONDITION_WORDS[m] for m in moves)
            + "."
        )
    return (
        f"Route a part through the shop floor. The floor has {nodes} stations, "
        f"labelled {', '.join(labels)}.\n\n"
        f"{body}\n\n"
        f"The part starts at station {labels[instance['start']]}. {sequence}\n\n"
        "Report the station the part finishes at. Write the last line as:\n"
        "FINAL: <station label>\n\nAnswer:\n"
    )


def _op_line(index, move, names):
    kind = move["kind"]
    if kind == "receive":
        return f"{index}. receive {move['value']} {names[move['item']]}"
    if kind == "ship":
        return f"{index}. ship {move['value']} {names[move['item']]}"
    if kind == "transfer":
        return (
            f"{index}. transfer {move['value']} {names[move['item']]} "
            f"to {names[move['to']]}"
        )
    if kind == "reprice":
        return f"{index}. set the unit price of {names[move['item']]} to ${move['value']}"
    if kind == "line_discount":
        return (
            f"{index}. take {move['value']}% off the unit price of "
            f"{names[move['item']]}"
        )
    if kind == "total_discount":
        return f"{index}. take {move['value']}% off the running total"
    if kind == "total_fee":
        return f"{index}. add a {move['value']}% fee to the running total"
    raise worlds.WorldError("E_SCHEMA", f"render {kind}")


def ledger(instance, style="work_order"):
    names = worlds.item_names(instance)
    if style == "compact":
        rows = "\n".join(
            f"{item['name']} | {item['stock']} | {item['price']}"
            for item in instance["items"]
        )
        ops = "\n".join(
            _op_line(i, m, names) for i, m in enumerate(instance["moves"], start=1)
        )
        return (
            "Ledger, three parts. Columns are part, quantity, unit price.\n"
            f"{rows}\nOperations, in order:\n{ops}\n"
            "Last line: FINAL: <part>=<qty>@<price>, ..., total=<total>\nAnswer:\n"
        )
    starts = "\n".join(
        f"  {item['name']}: {item['stock']} on hand at ${item['price']} each"
        for item in instance["items"]
    )
    ops = "\n".join(
        _op_line(i, m, names) for i, m in enumerate(instance["moves"], start=1)
    )
    return (
        "A stock ledger for three parts. The starting lines are:\n"
        f"{starts}\n\n"
        "Apply these operations in the order shown:\n"
        f"{ops}\n\n"
        "The running total is the sum over parts of quantity on hand times unit "
        "price. Whenever a part changes, the running total is recomputed from the "
        "lines. A percentage change to the total applies to the running total as it "
        "stands, in the order shown, and is always rounded down to a whole dollar.\n\n"
        "Report every final line and the total. Write the last line as:\n"
        "FINAL: <part>=<qty>@<price>, <part>=<qty>@<price>, "
        "<part>=<qty>@<price>, total=<total>\n\nAnswer:\n"
    )


def prompt(instance, style="work_order"):
    if style == "chatty":
        return _chatty(instance)
    if instance["family"] == "routing":
        return routing(instance, style)
    return ledger(instance, style)


def fields(case):
    """Typed per-step field targets, one vector per transition."""
    family = case["family"]
    rows = []
    for state in case["states"]:
        rows.append(worlds.gold_fields(family, case["instance"], state))
    return rows


def answer(case):
    return worlds.gold_answer(case["family"], case["instance"], case["endpoint"])
