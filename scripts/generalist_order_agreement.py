"""Count which study effects repeat on the same sources across two fitted orders."""

import argparse
from collections import Counter

from loopqwen.io import digest, save
from scripts.generalist_service_precision import portfolio
from scripts.generalist_service_scale_fit import ARMS, FOLDER, PIN


def compare(arms):
    first, second, replica_first, replica_second = [portfolio(a)[0] for a in arms]
    counts = Counter()
    families = {}
    rows = []
    for family in sorted(first):
        versions = [x[family] for x in (first, second, replica_first, replica_second)]
        if any(v.keys() != versions[0].keys() for v in versions):
            raise ValueError(f"Sources differ in {family}")
        family_counts = Counter()
        for source in sorted(versions[0]):
            a, b, c, d = (bool(v[source]) for v in versions)
            changes = (int(b) - a, int(d) - c)
            key = " / ".join(("loss", "tie", "gain")[z + 1] for z in changes)
            family_counts[key] += 1
            rows.append({"family": family, "source": source, "success": [a, b, c, d]})
        counts.update(family_counts)
        families[family] = family_counts
    if len(rows) != 340:
        raise ValueError(
            "Expected all 224 ordinary requests and 116 four-answer financial jobs"
        )
    return {"arms": arms, "all": counts, "families": families, "sources": rows}


def report(modulation=False):
    arms, folder, pin = ARMS, FOLDER, PIN
    if modulation:
        from scripts.generalist_modulation_fit import ARMS as MODULATED
        from scripts.generalist_modulation_fit import DEST
        from scripts.generalist_modulation_fit import PIN as DESIGN

        arms, folder, pin = MODULATED, DEST, DESIGN
    comparisons = {
        "trained_mechanism": arms,
        "first_recipe_vs_base": ("base", arms[0], "base", arms[2]),
        "second_recipe_vs_base": ("base", arms[1], "base", arms[3]),
    }
    result = {k: compare(v) for k, v in comparisons.items()}
    save(
        folder / "order-agreement.json",
        {
            "registration": digest(pin),
            "measurements": {a: digest(folder / (a + ".json")) for a in arms},
            "comparisons": result,
            "scope": "Descriptive open sources. At each order the second named reader is compared with the first. Each row contains the same source at both orders. A financial source passes only when all four forks pass. Training orders share the same starting weights and examples.",
        },
    )
    print({k: v["all"] for k, v in result.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--modulation", action="store_true")
    report(**vars(cli.parse_args()))
