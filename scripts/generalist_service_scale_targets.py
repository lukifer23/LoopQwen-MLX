"""Measure how the registered target shortening redistributes actual vocabulary supervision."""

from collections import Counter, defaultdict

from loopqwen.io import digest, read, save
from scripts.generalist_delivery_fit import positions
from scripts.generalist_grounded_sources import copy_positions
from scripts.generalist_service_scale_data import TRAIN
from scripts.generalist_service_scale_fit import FOLDER, MODES, PIN

CLOSE = 248069
END = 248046


def inspect(row, tokens):
    selected = positions({**row, "a": tokens})
    if CLOSE not in tokens:
        return {"continuation": len(selected)}, set(), None, 0
    boundary = tokens.index(CLOSE)
    first = boundary + 1
    while first < len(tokens) and tokens[first] in (198, 271):
        first += 1
    counts = Counter()
    visible = set()
    copied = copy_positions(row["compact"], tokens[:boundary])
    for i in selected:
        if i < boundary:
            counts["working"] += 1
        elif i == boundary:
            counts["close"] += 1
        elif i < first:
            counts["separator"] += 1
        elif tokens[i] == END:
            counts["end"] += 1
        else:
            counts["answer"] += 1
            visible.add(i - first)
    return counts, visible, tokens[first:], len(copied.intersection(selected))


def main():
    pin = read(PIN)
    if digest(TRAIN) != pin["training"]:
        raise ValueError("Training targets changed")
    sums = {m: Counter() for m in MODES}
    mass = {m: Counter() for m in MODES}
    by_family = {m: defaultdict(Counter) for m in MODES}
    overlap = defaultdict(Counter)
    rows = read(TRAIN)
    for row in rows:
        observed = []
        for mode, tokens in zip(
            MODES, (row["a"], row.get("full_answer", row["a"])), strict=True
        ):
            n, visible, answer, copies = inspect(row, tokens)
            total = sum(n.values())
            sums[mode].update(n)
            mass[mode].update({k: v / total for k, v in n.items()})
            by_family[mode][row["family"]].update(n)
            by_family[mode][row["family"]].update(
                rows=1, selected_working_copied=copies
            )
            observed.append((visible, answer))
        (brief, b), (full, f) = observed
        if b != f:
            raise ValueError("Shortening changed visible tokens")
        if b is not None:
            overlap[row["family"]].update(
                rows=1,
                common_answer_positions=len(brief & full),
                compact_only_positions=len(brief - full),
                full_only_positions=len(full - brief),
                rows_with_different_selected_answer_positions=brief != full,
            )
    save(
        FOLDER / "target-allocation.json",
        {
            "training": digest(TRAIN),
            "rows": len(rows),
            "selected_positions": sums,
            "family": by_family,
            "matched_visible_positions": overlap,
            "mean_per_update_loss_weight": {
                m: {k: v / len(rows) for k, v in mass[m].items()} for m in MODES
            },
            "scope": "The optimizer averages CE over selected positions for each example. A position has weight 1/n within that update. These are the actual target coefficients, independent of any model gradient magnitude. Source copies require an exact contiguous five-token match. Raw continuations are counted separately.",
        },
    )


if __name__ == "__main__":
    main()
