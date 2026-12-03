"""A fully counterbalanced eight-by-eight instrument, including an explicit hidden-channel test."""

from collections import Counter
from itertools import product
from loopqwen.data.procedure import HEADER, VALUES, execute
from loopqwen.io import save
from scripts.procedure_attempts import OUT, ROOT


def main():
    rows = []
    counts = Counter()
    for i, j in product(range(8), repeat=2):
        for orientation, order, reverse, word in product((0, 1), repeat=4):
            names = ["Ash", "Elm"][:: 1 if not orientation else -1]
            vals = [i, j]
            ops = [
                f"{n}: {'set to' if word else 'select'} {VALUES[(v - 1) % 8]}."
                for n, v in zip(names, vals)
            ]
            turns = [f"{n}: advance 1." for n in names]
            doc = (
                HEADER
                + "\n".join(
                    ops[:: 1 if not order else -1] + turns[:: -1 if not order else 1]
                )
                + "\n"
            )
            sign = 1 if reverse else -1
            q = (i + j + order + orientation) % 2
            amended = doc + f"{names[q]}: {'advance' if sign > 0 else 'retreat'} 1.\n"
            answers = []
            for e, text in enumerate((doc, amended)):
                state = execute(text)
                expected = [
                    VALUES[(v + (sign if e and k == q else 0)) % 8]
                    for k, v in enumerate(vals)
                ]
                if [state[n] for n in names] != expected:
                    raise ValueError(text)
                answers.append(expected)
            rows.append(
                dict(
                    original=doc,
                    amended=amended,
                    query_order=names,
                    answers=answers,
                    independent_pair=[i, j],
                    orientation=orientation,
                    operation_order=order,
                    word=word,
                    sign=sign,
                    affected=q,
                )
            )
            counts[i, j] += 1
    assert set(counts.values()) == {16}
    stats = {}
    for name, writer, reader in [
        ("one-eight-valued", lambda i, j: i, lambda v: (v, 0)),
        ("two-eight-valued", lambda i, j: (i, j), lambda v: v),
        (
            "eight-float-logits",
            lambda i, j: tuple(float(i * 8 + j) if k == 0 else 0.0 for k in range(8)),
            lambda a: divmod(int(a[0]), 8),
        ),
    ]:
        messages = {}
        accurate = 0
        for i, j in product(range(8), repeat=2):
            message = writer(i, j)
            pair = reader(message)
            messages[message] = pair
            accurate += pair == (i, j)
        stats[name] = dict(distinct_messages=len(messages), complete=accurate, total=64)
    from pathlib import Path
    from loopqwen.io import digest

    # Freeze only one representative materialization. The enumerator reconstructs all 1,024.
    save(ROOT / "balanced-example.json", rows[0])
    save(
        OUT / "balance.json",
        dict(
            source=digest(Path(__file__)),
            presentations=len(rows),
            independent_pairs=len(counts),
            per_pair=16,
            channels=stats,
        ),
    )


if __name__ == "__main__":
    main()
