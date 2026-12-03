"""Collect source-unique verified answer disagreements from training-only completions."""

from collections import Counter

from loopqwen.calculator_tool import execute
from loopqwen.checked_equation import NORMALIZE
from loopqwen.io import digest, read, save
from scripts.generalist_checked_equations import PARENT
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_mine import judgment


def build():
    prompts = DATA / "training-errors.json"
    if digest(prompts) != read(ROOT / "training-errors.json")["sha256"]:
        raise ValueError("Training acquisition changed")
    questions = {r["id"]: r for r in read(prompts)}
    held = {
        r["id"]
        for s in ("development", "confirmation", "transfer", "field")
        for r in read(DATA / (s + ".json"))
    }
    examples = {}
    reports = {}
    for arm, protocol in (
        (PARENT, "thinking"),
        (PARENT, "thinking-long"),
        ("base", "thinking-long"),
    ):
        report = OUT / "checked-equations/training-errors" / protocol / (arm + ".json")
        result = read(report)
        reports[str(report)] = digest(report)
        raws = {}
        for p in sorted(
            (OUT / "generation/training-errors" / protocol / "batch-8" / arm).glob(
                "*.json"
            )
        ):
            if digest(p) != result["inputs"][str(p)]:
                raise ValueError(p)
            raws.update((r["id"], r) for r in read(p)["rows"])
        for change in result["changed"]:
            key = change["id"]
            if (
                change["before"] is None
                or change["after"] is None
                or change["before"] == change["after"]
            ):
                continue
            q = questions[key]
            if key in held or q["group"] in examples:
                continue
            r = raws[key]
            chosen, rejected = (
                (change["new_answer"], r["visible"])
                if change["after"]
                else (r["visible"], change["new_answer"])
            )
            expr = change["trace"]["expression"].translate(NORMALIZE)
            if (
                str(execute([expr])[0]) != change["trace"]["computed"]
                or judgment(q["family"], chosen, q["gold"]) is not True
                or judgment(q["family"], rejected, q["gold"]) is not False
            ):
                raise ValueError("Unverified training pair")
            examples[q["group"]] = {
                "id": key,
                "source": q["group"],
                "family": q["family"],
                "arm": arm,
                "protocol": protocol,
                "prompt": q["prompt"],
                "proposal": r["text"],
                "chosen_answer": chosen,
                "rejected_answer": rejected,
                "equation": change["trace"],
                "reference": q["gold"],
                "kept_original": change["before"],
            }
    dest = OUT / "checked-equations/training-pairs.json"
    save(
        dest,
        {
            "source": digest(prompts),
            "inputs": reports,
            "source_count": len(examples),
            "family_counts": Counter(r["family"] for r in examples.values()),
            "examples": list(examples.values()),
            "scope": "Development and held-out predictions excluded. Earlier preference fits had access to this training acquisition. Chosen and rejected labels apply to the delivered scalar. The full model proposal is context and may contain incorrect intermediate reasoning.",
        },
    )
    print(dest, len(examples))


if __name__ == "__main__":
    build()
