"""Paired training documents with explicit withdrawals, exemptions and intermediate operands."""

from copy import deepcopy
import re

from .procedure import HEADER, VALUES, execute, world, FAMILIES


def training_group(step):
    group = deepcopy(world("bank-training", step, FAMILIES[step % len(FAMILIES)]))
    name = group["names"][group["target"]]
    other = group["names"][1 - group["target"]]
    # A query about the last instruction's input is certified by replaying the prefix.
    if step % 4:
        return group
    kind = (step // 4) % 3
    docs, labels, intermediates = [], [], []
    for edition, doc in enumerate(group["documents"]):
        lines = doc[len(HEADER) :].splitlines(keepends=True)
        index = next(
            (
                i
                for i, line in reversed(list(enumerate(lines)))
                if re.match(rf"{name}: (advance|retreat) ", line)
            ),
            None,
        )
        before = (
            execute(HEADER + "".join(lines[:index])).get(name, "unknown")
            if index is not None
            else "unknown"
        )
        intermediates.append(before)
        effective = lines.copy()
        if kind == 1 and edition and index is not None:
            # Later instructions survive withdrawal; apply the ordered remainder.
            doc += f"Amendment: withdraw the last movement of {name}. All remaining instructions stand.\n"
            effective.pop(index)
        if kind == 2:
            value = VALUES[(step // 12) % 8]
            doc += f"Standing exception: {other} always finishes at {value}, regardless of its movements.\n"
            effective.append(f"{other}: set to {value}.\n")
        state = execute(HEADER + "".join(effective))
        # Independent integer arithmetic, applied to rendered clauses.
        check = {}
        for line in effective:
            entity, action = line.rstrip(".\n").split(": ")
            if action.startswith(("set to ", "select ")):
                check[entity] = VALUES.index(action[-1])
            elif action == "setting disputed":
                check[entity] = None
            elif check.get(entity) is not None:
                op, amount = action.split()
                check[entity] = (
                    check[entity] + int(amount) * (1 if op == "advance" else -1)
                ) % 8
        expected = [
            VALUES[check[n]] if check.get(n) is not None else "unknown"
            for n in group["names"]
        ]
        if expected != [state.get(n, "unknown") for n in group["names"]]:
            raise ValueError("amendment references disagree")
        docs.append(doc)
        labels.append(expected)
    group["documents"], group["answers"] = docs, labels
    group["questions"].append(
        f"Before its last written movement, what was the setting of {name}? Use the original instructions before any amendment.\nAnswer:"
    )
    for answers, intermediate in zip(labels, intermediates, strict=True):
        answers.append(intermediate)
    return group
