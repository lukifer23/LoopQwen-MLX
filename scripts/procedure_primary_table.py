"""Regenerate the fixed-cohort primary paper table directly from free continuations."""

from pathlib import Path
import numpy as np
from loopqwen.io import read, save
from scripts.procedure_layout import OUT, ROOT
from scripts.procedure_outcomes import paired, summarize

MODELS = ("base", "r1", "k1", "w2", "k1-seed71093", "w2-seed71093")
LABELS = (
    "Untouched Base",
    "Starting R1",
    "K1, first fit",
    "W2/R1, first fit",
    "K1, second fit",
    "W2/R1, second fit",
)


def pct(x):
    return f"{100 * x:.2f}"


def run():
    expected = {w["id"]: w for w in read(ROOT / "rules-confirmation.json")}
    panels = {}
    for arm in MODELS:
        rows = read(OUT / "shared-confirmation" / (arm + ".json"))
        panel = {w["id"]: w["results"] for w in rows}
        if panel.keys() != expected.keys() or len(rows) != len(expected):
            raise ValueError(arm)
        for key, rs in panel.items():
            if len(rs) != 4 or {(r["edition"], r["query"]) for r in rs} != {
                (0, 0),
                (0, 1),
                (1, 0),
                (1, 1),
            }:
                raise ValueError(key)
            for r in rs:
                gold = expected[key]["answers"][r["edition"]][r["query"]]
                if r["gold"] != gold or (r["text"].strip() == gold) != r["correct"]:
                    raise ValueError((key, r))
        panels[arm] = panel
    primary = {}
    for d in (1, 2, 3, 0):
        sub = {
            arm: {k: rs for k, rs in v.items() if not d or expected[k]["depth"] == d}
            for arm, v in panels.items()
        }
        contrast = {
            tag: paired(sub[a], sub[b])
            for tag, (a, b) in {
                "first-k1-acquisition": ("k1", "r1"),
                "replicate-k1-acquisition": ("k1-seed71093", "r1"),
                "first-depth": ("w2", "k1"),
                "replicate-depth": ("w2-seed71093", "k1-seed71093"),
            }.items()
        }
        keys = sorted(sub["r1"])
        loopvs = np.array(
            [
                np.mean(
                    [
                        int(all(r["correct"] for r in sub[a][key]))
                        - int(all(r["correct"] for r in sub[b][key]))
                        for a, b in (("w2", "k1"), ("w2-seed71093", "k1-seed71093"))
                    ]
                )
                for key in keys
            ]
        )
        intervals = np.quantile(
            np.random.default_rng(17834)
            .choice(loopvs, (20000, len(keys)))
            .mean(axis=1),
            [0.025, 0.975],
        )
        primary[str(d)] = dict(
            arms={a: summarize(g) for a, g in sub.items()},
            paired=contrast,
            two_fit_mean_depth_difference=float(loopvs.mean()),
            interval=intervals.tolist(),
        )
    save(OUT / "confirmation-results.json", primary)
    lines = [
        "#table(columns:(1.7fr,1fr,1fr,1fr,1fr),inset:4pt,",
        "[*Frozen model*],[*One /120*],[*Two /120*],[*Three /120*],[*Total /360*],",
    ]
    for arm, label in zip(MODELS, LABELS, strict=True):
        vals = [primary[str(d)]["arms"][arm]["complete"] for d in (1, 2, 3, 0)]
        lines.append(f"[{label}]," + ",".join(f"[{n}]" for n in vals) + ",")
    lines.append(")")
    lines.append("")
    for key, label in (
        ("first-k1-acquisition", "first fit"),
        ("replicate-k1-acquisition", "replication"),
    ):
        c = primary["1"]["paired"][key]
        lo, hi = c["paired_percentile_interval"]
        lines.append(
            f"The {label} gained {pct(c['gain'])} points at one operation versus its actual initialization (95% source-paired interval {pct(lo)} to {pct(hi)}), rescuing {c['rescued']} complete groups and spoiling {c['spoiled']}."
        )
    pooled = primary["0"]
    lo, hi = pooled["interval"]
    lines.append(
        f"The W2/R1 advantage over matched K1, averaged over the two fitted pairs and resampled by common source, was {pct(pooled['two_fit_mean_depth_difference'])} points across all depths (95% interval {pct(lo)} to {pct(hi)}). The shared confirmation cohort contains 360 independent worlds and 8,640 generated answers."
    )
    Path("paper/procedure/confirmation.typ").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    run()
