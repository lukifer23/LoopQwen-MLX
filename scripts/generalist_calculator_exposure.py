"""Compare actual optimizer inputs and timings across the two exhibit objectives."""

from collections import Counter, defaultdict

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import FOLDER


def summarize():
    arms = {}
    matching = []
    for mode in ("scalar", "program"):
        grouped = defaultdict(Counter)
        inputs = []
        sequence = []
        for step in range(64, 2049, 64):
            path = FOLDER / "fit" / f"calculator-{mode}-12031-{step}.json"
            pack = read(path)
            if pack["updates"] != step or len(pack["records"]) != 64:
                raise ValueError(path)
            inputs.append(digest(path))
            for row in pack["records"]:
                sequence.append(
                    [
                        row[k]
                        for k in (
                            "step",
                            "source",
                            "edition",
                            "query",
                            "family",
                            "work_targets",
                        )
                    ]
                )
                group = grouped[row["family"]]
                group["examples"] += 1
                for key in ("sequence", "work_targets", "final_targets", "seconds"):
                    group[key] += row[key]
        if [r[0] for r in sequence] != list(range(1, 2049)):
            raise ValueError("Noncontiguous fit")
        if matching and matching != sequence:
            raise ValueError(
                "Input sources, order, edition, question or intermediate counts differ"
            )
        matching = sequence
        arms[mode] = dict(
            packs=inputs, families=grouped, total_optimizer_seconds=pack["seconds"]
        )
    save(
        FOLDER / "matched-exposure.json", dict(arms=arms, paired_updates=len(matching))
    )
    for mode, value in arms.items():
        print(mode, dict(value["families"]))


if __name__ == "__main__":
    summarize()
