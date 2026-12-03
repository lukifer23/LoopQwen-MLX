"""Enroll verified disagreements from the same training question across real native decodes."""

from collections import Counter, defaultdict

from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_mine import judgment

PARENT = "distilled-12031-4096-q8"


def collect():
    panel = DATA / "training-errors.json"
    cohort = digest(panel)
    if cohort != read(ROOT / "training-errors.json")["sha256"]:
        raise ValueError("Changed training cohort")
    enrolled = read(panel)
    runs = {}
    costs = {}
    for name, arm, protocol in (
        ("short", PARENT, "thinking"),
        ("long_student", PARENT, "thinking-long"),
        ("long_base", "base", "thinking-long"),
    ):
        folder = OUT / "generation/training-errors" / protocol / "batch-8" / arm
        paths = sorted(folder.glob("*.json"))
        batches = [read(p) for p in paths]
        rows = [r for b in batches for r in b["rows"]]
        if [r["id"] for r in rows] != [r["id"] for r in enrolled] or any(
            b["identity"]["cohort"] != cohort for b in batches
        ):
            raise ValueError(f"Incomplete or different enrolled requests in {name}")
        runs[name] = rows
        costs[name] = {
            "arm": arm,
            "protocol": protocol,
            "seconds": sum(b["batch_seconds"] for b in batches),
            "tokens": sum(len(r["ids"]) for r in rows),
            "batches": {p.name: digest(p) for p in paths},
        }
    counts = defaultdict(Counter)
    decisions = []
    pairs = []
    for i, item in enumerate(enrolled):
        flags = {}
        for tag, rows in runs.items():
            r = rows[i]
            flags[tag] = (
                judgment(r["family"], r["visible"], item["gold"])
                if r["visible"] and not r["capped"]
                else None
            )
        code = {
            tag: ("correct" if v is True else "wrong" if v is False else "unknown")
            for tag, v in flags.items()
        }
        family = item["family"]
        counts[family][tuple(code.values())] += 1
        decisions.append({"id": item["id"], "family": family, "verifier": code})

        # Priority among multiple correct decodes is fixed by observed completion length.
        # Each question contributes at most one training pair.
        ranked = sorted((len(rows[i]["ids"]), tag) for tag, rows in runs.items())
        good = next((tag for _, tag in ranked if flags[tag] is True), None)
        bad = next((tag for _, tag in ranked if flags[tag] is False), None)
        if good and bad:
            pairs.append(
                {
                    "id": item["id"],
                    "family": family,
                    "p": item["prompt_ids"],
                    "chosen_from": good,
                    "chosen": runs[good][i]["ids"],
                    "rejected_from": bad,
                    "rejected": runs[bad][i]["ids"],
                }
            )
    dest = DATA / "native-demonstrations.json"
    save(dest, pairs)
    rescues = Counter(
        r["family"]
        for r in decisions
        if r["verifier"]["short"] == "wrong"
        and "correct" in (r["verifier"]["long_student"], r["verifier"]["long_base"])
    )
    keeps = Counter(
        r["family"]
        for r in decisions
        if r["verifier"]["short"] == "correct"
        and "wrong" in (r["verifier"]["long_student"], r["verifier"]["long_base"])
    )
    save(
        OUT / "native-demonstrations.json",
        {
            "study": digest(ROOT / "native-demonstrations.md"),
            "cohort": cohort,
            "dataset": digest(dest),
            "n": len(enrolled),
            "verified_pairs": len(pairs),
            "long_rescues": dict(rescues),
            "keep_short": dict(keeps),
            "eligible_for_training": sum(rescues.values()) >= 30 and len(rescues) >= 2,
            "ordered_tags": list(runs),
            "by_family": {
                f: {"/".join(k): v for k, v in c.items()} for f, c in counts.items()
            },
            "costs": costs,
            "decisions": decisions,
        },
    )
    print(len(enrolled), len(pairs), rescues, keeps)


if __name__ == "__main__":
    collect()
