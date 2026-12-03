"""Freeze training exposure and the independent paired instrument panel."""

from collections import Counter
from scripts.procedure_attempts import ROOT
from scripts.procedure_routing import OUT
from loopqwen.data.procedure import world, census, FAMILIES, execute
from loopqwen.io import save, digest
import random


def main():
    train = []
    for i in range(384):
        w = world("training", i, FAMILIES[i % 6])
        rng = random.Random(f"p1-view-{i}")
        e, q = rng.randrange(2), rng.randrange(2)
        train.append(
            dict(
                id=w["id"],
                doc=w["documents"][e],
                question=w["questions"][q],
                answer=w["answers"][e][q],
            )
        )
    panel = [
        world("development", i, "single" if i < 32 else FAMILIES[1 + (i - 32) % 5])
        for i in range(64)
    ]
    seen = {r["doc"] for r in train}
    assert not seen.intersection(doc for w in panel for doc in w["documents"])
    paths = {}
    for name, data in (("fit", train), ("development", panel)):
        p = ROOT / (name + ".json")
        save(p, data)
        paths[name] = digest(p)
    stats = Counter()
    for w in panel:
        for doc, ans in zip(w["documents"], w["answers"]):
            values = execute(doc)
            for n, g in zip(w["names"], ans):
                stats["direct"] += values.get(n, "unknown") == g
                stats["always_A"] += g == "A"
                stats["last_explicit"] += (
                    doc.split("select ")[-1][:1] == g
                    if "select " in doc
                    else doc.split("set to ")[-1][:1] == g
                )
                stats["n"] += 1
    save(OUT / "instrument.json", dict(**census(), hashes=paths, cheap=stats))


if __name__ == "__main__":
    main()
