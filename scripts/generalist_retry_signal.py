"""Measure whether the deployed verifier ranks genuine revision opportunities."""

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_service_retry import ARMS, CHOICES, DEST, FIRST


def ranking(rows):
    discordant = [r for r in rows if r["change"]]
    y = np.array([r["change"] > 0 for r in discordant])
    if not y.any() or y.all():
        return {"discordant": len(y), "rescues": int(y.sum()), "auc": None}
    scores = np.array([[r[k] for r in discordant] for k in ("margin", "length")])
    diff = scores[:, y, None] - scores[:, None, :][:, :, ~y]
    concordance = (diff > 0).astype(float) + 0.5 * (diff == 0)
    # One observation per distinct enrolled source here. Resample within the
    # two outcome classes and on identical draws for both competing rankings.
    rng = np.random.default_rng(50687)
    yes = rng.multinomial(int(y.sum()), np.full(y.sum(), 1 / y.sum()), size=20000)
    no = rng.multinomial(
        int((~y).sum()), np.full((~y).sum(), 1 / (~y).sum()), size=20000
    )
    draw = np.stack(
        [((yes @ c) * no).sum(axis=1) / (y.sum() * (~y).sum()) for c in concordance]
    )
    auc = concordance.mean(axis=(1, 2))

    def summary(point, values):
        return {
            "auc": float(point),
            "interval": np.quantile(values, [0.025, 0.975]).tolist(),
        }

    return {
        "discordant": len(y),
        "rescues": int(y.sum()),
        "spoils": int((~y).sum()),
        "margin": summary(auc[0], draw[0]),
        "length": summary(auc[1], draw[1]),
        "paired_margin_minus_length": summary(auc[0] - auc[1], draw[0] - draw[1]),
    }


def audit(arm):
    path = DEST / (arm + ".json")
    grades = {r["id"]: r for r in read(path)["rows"]}
    lens = {
        r["id"]: len(r["ids"])
        for p in sorted((FIRST / arm).glob("*.json"))
        for r in read(p)["rows"]
    }
    choices = {
        r["id"]: r
        for p in sorted((CHOICES / arm).glob("*.json"))
        for r in read(p)["rows"]
    }
    if (
        grades.keys() != choices.keys()
        or grades.keys() != lens.keys()
        or len({r["first"]["group"] for r in grades.values()}) != len(grades)
    ):
        raise ValueError("Different or repeated enrolled sources")
    checked = []
    free = oracle = constrained = fixed_rescue = fixed_spoil = 0
    bins = {}
    for k, r in grades.items():
        a, b = (int(r[m]["content"]) for m in ("first", "retry"))
        c = choices[k]
        free += a
        oracle += bool(a or b)
        available = c["reason"] == "checked"
        picked = b if c["retry"] else a
        if available:
            checked.append(
                {"margin": c["log_odds_for_retry"], "length": lens[k], "change": b - a}
            )
        else:
            fixed_rescue += picked > a
            fixed_spoil += picked < a
        constrained += max(a, b) if available else picked
        counts = bins.setdefault(
            c["reason"],
            {
                "requests": 0,
                "original": 0,
                "sampled": 0,
                "selected": 0,
                "original_only": 0,
                "sample_only": 0,
                "both_correct": 0,
                "both_wrong": 0,
            },
        )
        counts["requests"] += 1
        counts["original"] += a
        counts["sampled"] += b
        counts["selected"] += picked
        counts["original_only"] += a > b
        counts["sample_only"] += b > a
        counts["both_correct"] += a * b
        counts["both_wrong"] += (1 - a) * (1 - b)
    if oracle != read(path)["oracle_ceiling"]["content"]:
        raise ValueError("Original ceiling changed")
    return {
        "scores": digest(path),
        "free": free,
        "unrestricted_oracle": oracle,
        "eligibility_constrained_oracle": constrained,
        "forced_rescues": fixed_rescue,
        "forced_spoils": fixed_spoil,
        "by_reason": bins,
        "rank_disagreements": ranking(checked),
    }


def report():
    arms = {a: audit(a) for a in ARMS if (DEST / (a + ".json")).exists()}
    if not arms:
        raise ValueError("No complete scored retry cohort")
    save(
        DEST / "signal.json",
        {
            "arms": arms,
            "scope": "Open 224-source development only. AUROC measures whether a checked answer pair with a beneficial change gets a higher score than a checked pair with a harmful change. Tied ranks receive half credit. Both scorings use identical sources and the same resampled pairs. The bootstrap conditions on the numbers of discordant positive and negative sources. An untrained length score ranks longer original generations first. The eligibility-constrained oracle can choose freely only where the actual service invokes the verifier.",
        },
    )
    for a, r in arms.items():
        print(
            a,
            r["free"],
            r["eligibility_constrained_oracle"],
            r["unrestricted_oracle"],
            r["rank_disagreements"],
        )


if __name__ == "__main__":
    report()
