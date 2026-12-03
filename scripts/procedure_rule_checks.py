"""Score enrolled rulebook shortcuts and paired behavior by edit relevance."""

from collections import Counter, defaultdict
import re
from loopqwen.io import read, save
from loopqwen.data.rulebook import execute
from scripts.procedure_layout import ROOT, OUT


def summarize():
    prior = Counter()
    by_depth = defaultdict(Counter)
    for old in read(ROOT / "rules-training.json"):
        for labels in old["answers"]:
            prior.update(labels)
            by_depth[old["depth"]].update(labels)
    mode = max(sorted(prior), key=prior.get)
    depth_modes = {d: max(sorted(c), key=c.get) for d, c in by_depth.items()}
    result = {}
    for panel, folder in (
        ("evaluation", "rules-eval"),
        ("seed71093", "rules-eval-71093"),
        ("four-state", "four-state"),
        ("confirmation", "shared-confirmation"),
    ):
        data = read(ROOT / f"rules-{panel}.json")
        cohorts = {w["id"]: w for w in data}
        score = defaultdict(Counter)
        for w in data:
            heuristic = defaultdict(list)
            for e, doc in enumerate(w["documents"]):
                for q, question in enumerate(w["questions"]):
                    start, ops = re.search(
                        r"Start at ([A-H])\. Apply (.*?)\. Where", question
                    ).groups()
                    ops = ops.split(" then ")
                    actual = execute(doc, start, ops)[-1]
                    if actual != w["answers"][e][q]:
                        raise ValueError(w["id"])
                    for tag, pick in {
                        "executor": actual,
                        "fixed_A": "A",
                        "training_modal": mode,
                        "operation_count": depth_modes.get(len(ops), mode),
                        "start": start,
                        "last_mentioned": doc.rstrip()[-2],
                        "last_operation_only": execute(doc, start, ops[-1:])[-1],
                        "ignore_amendment": execute(w["documents"][0], start, ops)[-1],
                    }.items():
                        heuristic[tag].append(pick == actual)
            for tag, flags in heuristic.items():
                score[tag]["correct"] += sum(flags)
                score[tag]["complete"] += all(flags)
                score[tag]["n"] += len(flags)
                score[tag]["worlds"] += 1
        model = {}
        for p in sorted((OUT / folder).glob("*.json")):
            by = defaultdict(Counter)
            for row in read(p):
                w = cohorts[row["id"]]
                picks = {(x["edition"], x["query"]): x["pick"] for x in row["results"]}
                for q in range(2):
                    a, b = [x[q] for x in w["answers"]]
                    x, y = picks[0, q], picks[1, q]
                    counts = by["affected" if a != b else "unchanged"]
                    counts["pairs"] += 1
                    counts["both_correct"] += x == a and y == b
                    counts["changed_output"] += x != y
                    counts["original_only"] += x == a and y != b
                    counts["revised_only"] += x != a and y == b
                    counts["neither_correct"] += x != a and y != b
            model[p.stem] = by
        result[panel] = dict(shortcuts=score, models=model)
    save(OUT / "rule-behavior.json", result)


if __name__ == "__main__":
    summarize()
