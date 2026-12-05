"""Attribute changes in ordinary delivered answers to observed actions, caps, and service phases."""

from collections import Counter, defaultdict

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import ACTORS, FOLDER
from scripts.generalist_material import OUT


def outcomes(arm):
    protocol = "thinking-calculator"
    source = OUT / "scores/development" / protocol / "batch-8" / (arm + ".json")
    exact = {r["id"]: r for r in read(source)["rows"]}
    report = OUT / "content/development" / protocol / (arm + ".json")
    content = {r["id"]: r["screen"] for r in read(report)["rows"]}
    costs = Counter()
    hashes = {str(f): digest(f) for f in (source, report)}
    rows = {}
    for f in sorted(
        (OUT / "generation/development" / protocol / "batch-8" / arm).glob("*.json")
    ):
        batch = read(f)
        hashes[str(f)] = digest(f)
        for k in (
            "prompt_time",
            "decode_time",
            "generation_tokens",
            "generation_steps",
        ):
            costs[k] += batch["performance"][k]
        costs["total_seconds"] += batch["batch_seconds"]
        for r in batch["rows"]:
            q = r["id"]
            s = exact[q]
            if q in rows or s["group"] != r["group"] or s["capped"] != r["capped"]:
                raise ValueError(q)
            if q not in content and r["family"] != "instruction-following":
                raise ValueError("Missing ordinary content screen")
            cut = r["ids"].index(248069) if 248069 in r["ids"] else len(r["ids"])
            rows[q] = dict(
                exact=s["primary"],
                screen=content.get(q, s.get("strict_checker", False)),
                lenient=s["lenient"],
                capped=r["capped"],
                delivered=s["delivered"],
                family=r["family"],
                action=r["action"]["status"],
                answer=r["visible"],
                work_tokens=cut,
                generated_tokens=len(r["ids"]),
            )
    if len(rows) != 224 or set(rows) != set(exact):
        raise ValueError("Incomplete ordinary panel")
    return rows, costs, hashes


def main():
    predictions, costs, dependencies = {}, {}, {}
    for arm in ACTORS:
        predictions[arm], costs[arm], dependencies[arm] = outcomes(arm)
    effects = {}
    for arm, ref in (
        (ACTORS[-1], ACTORS[1]),
        (ACTORS[-2], ACTORS[1]),
        (ACTORS[-1], ACTORS[-2]),
        (ACTORS[-1], ACTORS[0]),
    ):
        data = {}
        for metric in ("exact", "screen"):
            counts = defaultdict(Counter)
            disagreements = []
            for q, now in predictions[arm].items():
                prior = predictions[ref][q]
                if now["family"] != prior["family"]:
                    raise ValueError(q)
                state = (
                    ("rescued" if now[metric] else "spoiled")
                    if now[metric] != prior[metric]
                    else "unchanged"
                )
                counts[state]["requests"] += 1
                if state != "unchanged":
                    for name, row in (("candidate", now), ("control", prior)):
                        counts[state][name + "_caps"] += row["capped"]
                        counts[state][name + "_ordinary_text"] += (
                            row["action"] == "ordinary"
                        )
                        counts[state][name + "_no_delivery"] += not row["delivered"]
                        counts[state][name + "_lenient"] += row["lenient"]
                    disagreements.append(
                        dict(id=q, state=state, candidate=now, control=prior)
                    )
            data[metric] = dict(counts=counts, disagreements=disagreements)
        effects[arm + "-vs-" + ref] = data
    save(
        FOLDER / "ordinary-errors.json",
        dict(
            inputs=dependencies,
            costs=costs,
            effects=effects,
            scope="Same public requests and optional executor. Screen uses strict instruction checks where a separate content grade is undefined. Cap and action counts overlap. Cost breakdown uses observed native timings, not a matched-clock experiment.",
        ),
    )
    for k, v in effects.items():
        print(k, {m: x["counts"] for m, x in v.items()})
    print(costs)


if __name__ == "__main__":
    main()
