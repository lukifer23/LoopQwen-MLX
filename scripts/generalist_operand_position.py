"""Predict a supported mention from its ordinal in the reference calculation alone."""

from collections import Counter, defaultdict

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_operand_data import FOLDER, TRAIN
from scripts.generalist_operand_probe import PUBLIC


def fit(rows):
    counts = defaultdict(Counter)
    for r in rows:
        n = len(r["keys"])
        for i, u in enumerate(r["uses"]):
            choice = [j for j, b in enumerate(u["positive"]) if b]
            for j in choice:
                counts[(n, i)][j] += 1 / len(choice)
                counts[(n, None)][j] += 1 / len(choice)
    return counts


def predict(counts, r):
    n = len(r["keys"])
    marginal = counts.get((n, None), {})
    total = sum(marginal.values()) + n
    out = []
    for i, u in enumerate(r["uses"]):
        conditional = counts.get((n, i), {})
        # One pseudocount distributed as the add-one-smoothed marginal.
        pick = max(
            range(n),
            key=lambda j: conditional.get(j, 0) + (1 + marginal.get(j, 0)) / total,
        )
        out.append({"predicted_index": pick, "correct": u["positive"][pick]})
    return {
        "source": r["source"],
        "decisions": out,
        "hits": sum(v["correct"] for v in out),
        "n": len(out),
    }


def main():
    train = [r for r in read(TRAIN) if r.get("uses")]
    dev = read(PUBLIC)
    if len({r["source"] for r in train}) != len(train):
        raise ValueError("Training source repeated")
    fitted = fit(train)
    phases = {
        "leave_one_training_source_out": [
            predict(fit(train[:i] + train[i + 1 :]), r) for i, r in enumerate(train)
        ],
        "development": [predict(fitted, r) for r in dev],
    }
    out = {}
    for name, rs in phases.items():
        n = sum(r["n"] for r in rs)
        hits = sum(r["hits"] for r in rs)
        out[name] = {
            "sources": len(rs),
            "n": n,
            "hits": hits,
            "accuracy": hits / n,
            "source_accuracy": float(np.mean([r["hits"] / r["n"] for r in rs])),
            "rows": rs,
        }
    save(
        FOLDER / "probe/position-only.json",
        {
            "training": digest(TRAIN),
            "development": digest(PUBLIC),
            "phases": out,
            "scope": "Teacher-forced diagnostic with no model weights, question words, operand values or gold prefix text. Inputs are the number of public mentions and the ordinal of the current supervised literal in the reference working. Ties choose the earliest source mention. Training predictions leave one entire question out. Development always uses only the 255 training questions.",
        },
    )
    print({k: (r["hits"], r["n"], r["source_accuracy"]) for k, r in out.items()})


if __name__ == "__main__":
    main()
