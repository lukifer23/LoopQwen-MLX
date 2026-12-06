"""Adjudicate the primary questions independently of any optional service panels."""

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import FOLDER as EXHIBITS
from scripts.generalist_decision_results import effect
from scripts.generalist_operand_campaign import LONG, PARENT
from scripts.generalist_operand_data import ARMS, FOLDER, OUT, PIN, SEEDS
from scripts.generalist_operand_results import NUMERIC, flags, paired_sources


def report():
    def costs(a):
        p = OUT / "scores/development" / LONG / "batch-8" / (a + ".json")
        return read(p)["seconds"]

    def jobs(a):
        return {
            k: read(EXHIBITS / k / (a + ".json"))["complete"]
            for k in ("exhibits", "calculator-tatqa")
        }

    base = flags("base", LONG)
    parent = jobs(PARENT)
    rows = {}
    mechanism = []
    for seed in SEEDS:
        hard, aligned = [f"operand-{m}-{seed}-1536-q8" for m in ("hard", "aligned")]
        twin = flags(hard, LONG)
        for a in (hard, aligned):
            ra = flags(a, LONG)
            content = paired_sources([(ra, base)], "content")
            strict = paired_sources([(ra, base)], "exact")
            numerical = paired_sources([(ra, twin)], "exact", NUMERIC)
            if a == aligned:
                mechanism.append((ra, twin))
            retention = read(OUT / "retention-effects" / (a + "-vs-base.json"))
            measurements = retention["measurements"]
            peers = jobs(a)
            finance = effect([(peers, parent)])
            expense = costs(a)
            gates = {
                "content": content["material"],
                "families": all(v["gain"] >= 0 for v in content["families"].values()),
                "speed": expense <= 0.75 * costs("base"),
                "prose": all(v["nll_penalty"] <= 0.1 for v in measurements.values()),
                "financial_preservation": bool(finance["gain"] >= -0.03),
            }
            rows[a] = {
                "content": content,
                "strict": strict,
                "completed_content": paired_sources([(ra, base)], "finished_content"),
                "numeric_vs_hard": numerical,
                "long_seconds": expense,
                "prose": measurements,
                "discrimination": retention["choice_discrimination"],
                "publishers": {k: sum(v.values()) for k, v in peers.items()},
                "contrast_vs_parent": finance,
                "gates": gates,
            }
    save(
        FOLDER / "primary.json",
        {
            "registration": digest(PIN),
            "arms": rows,
            "base_seconds": costs("base"),
            "whole_model_pass": {
                mode: all(
                    all(rows[a]["gates"].values()) for a in ARMS if f"-{mode}-" in a
                )
                for mode in ("hard", "aligned")
            },
            "alignment_pass": all(
                rows[a]["numeric_vs_hard"]["material"] for a in ARMS if "-aligned-" in a
            ),
            "numerical_pooled": paired_sources(mechanism, "exact", NUMERIC),
        },
    )


if __name__ == "__main__":
    report()
