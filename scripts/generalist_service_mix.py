"""Estimate how the observed whole-workload result changes with the share of financial jobs."""

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_operand_campaign import LONG
from scripts.generalist_service_precision import ARM as QBASE
from scripts.generalist_service_precision import DEST as PRECISION
from scripts.generalist_service_precision import portfolio
from scripts.generalist_service_scale_fit import ARMS, FOLDER, OUT, PARENT


def measured(arm, ctrl):
    candidate, tc = portfolio(arm)
    control, tb = portfolio(ctrl)
    rng = np.random.default_rng(103471)
    draws = np.zeros((2, 20000))
    point = np.zeros(2)
    for family, outcomes in sorted(candidate.items()):
        other = control[family]
        if outcomes.keys() != other.keys():
            raise ValueError("Source cohorts differ")
        delta = np.array([int(outcomes[k]) - int(other[k]) for k in sorted(outcomes)])
        idx = int(family in ("exhibits", "calculator-tatqa"))
        denom = (224, 116)[idx]
        point[idx] += delta.sum() / denom
        draws[idx] += rng.choice(delta, size=(20000, len(delta))).sum(1) / denom
    ordinary_c, ordinary_b = (
        read(OUT / "scores/development" / LONG / "batch-8" / (a + ".json"))["seconds"]
        for a in (arm, ctrl)
    )
    values = []
    for weight in (0.0, 0.05, 0.1, 0.25, 116 / 340, 0.5, 1.0):
        d = (1 - weight) * draws[0] + weight * draws[1]
        values.append(
            {
                "financial_share": weight,
                "accuracy_difference": float(
                    point[0] * (1 - weight) + point[1] * weight
                ),
                "paired_interval": np.quantile(d, [0.025, 0.975]).tolist(),
                "candidate_seconds_per_job": (1 - weight) * ordinary_c / 224
                + weight * (tc - ordinary_c) / 116,
                "comparator_seconds_per_job": (1 - weight) * ordinary_b / 224
                + weight * (tb - ordinary_b) / 116,
            }
        )
    p, q = point
    crossing = float(p / (p - q)) if p * q < 0 else None
    mask = draws[0] * draws[1] < 0
    if mask.any():
        roots = draws[0, mask] / (draws[0, mask] - draws[1, mask])
        conditional = np.quantile(roots, [0.025, 0.975]).tolist()
    else:
        conditional = None
    return {
        "ordinary_difference": float(p),
        "financial_difference": float(q),
        "crossing": crossing,
        "bootstrap_draws_with_interior_crossing": int(mask.sum()),
        "draws": len(mask),
        "conditional_crossing_interval": conditional,
        "mix": values,
    }


def report():
    complete = [a for a in ARMS if (FOLDER / (a + ".json")).is_file()]
    comparators = ["base", PARENT]
    if (PRECISION / "result.json").is_file() and read(PRECISION / "result.json")[
        "complete"
    ]:
        comparators.append(QBASE)
    rows = {
        a: {ctrl: measured(a, ctrl) for ctrl in comparators if a != ctrl}
        for a in (PARENT, *complete)
    }
    save(
        FOLDER / "workload-mix.json",
        {
            "inputs": {a: digest(FOLDER / (a + ".json")) for a in complete},
            "readers": rows,
            "scope": "Descriptive mixture sensitivity on open data. An ordinary request counts once and a financial source succeeds only when all four forks do. The proportions within each group remain fixed. Bootstrap draws pair source outcomes within each of nine strata. A crossing interval is conditional on a draw having an interior crossing. Times interpolate measured homogeneous batch costs and do not model a new mixed scheduler.",
        },
    )
    for a in complete:
        print(a, rows[a]["base"]["crossing"])


if __name__ == "__main__":
    report()
