"""Compare every frozen reader with all 688 ordinary and publisher requests available."""

from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_anchor_workload import workload
from scripts.generalist_calculator_results import FOLDER as EXHIBITS
from scripts.generalist_decision_teacher import ARMS, FOLDER
from scripts.generalist_material import OUT

ENROLLMENT = Path("research/diagnostics/generalist/decision-portfolio.json")


def enroll():
    ordinary = OUT / "scores/development/thinking-calculator/batch-8"
    folders = (ordinary, EXHIBITS / "exhibits", EXHIBITS / "calculator-tatqa")
    existing = sorted(
        set.intersection(
            *({p.stem for p in folder.glob("*.json")} for folder in folders)
        )
        - set(ARMS)
    )
    files = {
        str(folder / (arm + ".json")): digest(folder / (arm + ".json"))
        for arm in existing
        for folder in folders
    }
    save(
        ENROLLMENT,
        {
            "comparators": existing,
            "new": ARMS,
            "historical_records": files,
            "scope": "Open historical comparisons on one fixed 688-query workload. Include every reader with complete native thinking and calculator-scored ordinary, FinQA and TAT-QA records at enrollment, plus both preserved readers. Equal job weighting. Retention-qualified frontier requires separately measured book and documentation penalties <=0.10 nats/token. Missing retention or long-budget results are unknown. Historical service times are separate runs on the same Mac. This description cannot promote a general release.",
        },
    )


def frontier(rows):
    return sorted(
        name
        for name, row in rows.items()
        if not any(
            other["correct"] >= row["correct"]
            and other["seconds"] <= row["seconds"]
            and (other["correct"] > row["correct"] or other["seconds"] < row["seconds"])
            for other in rows.values()
        )
    )


def main(operands=False):
    pin = read(ENROLLMENT)
    model_names = [*pin["comparators"], *pin["new"]]
    incomplete = []
    destination = FOLDER
    if operands:
        from scripts.generalist_operand_data import ARMS as NEW
        from scripts.generalist_operand_data import FOLDER as OPERANDS

        missing = [a for a in NEW if not (OUT/"scores/development/thinking-calculator/batch-8"/(a+".json")).exists()]
        incomplete.extend(missing)
        model_names.extend(a for a in NEW if a not in missing)
        destination = OPERANDS
    for f, v in pin["historical_records"].items():
        if digest(Path(f)) != v:
            raise ValueError(f)
    rows = {}
    base = read(OUT / "retention/base.json")["summary"]
    expected = None
    for arm in model_names:
        jobs, stats = workload(arm)
        ids = {k: set(v) for k, v in jobs.items()}
        if expected is not None and ids != expected:
            raise ValueError("Historical source sets differ")
        expected = ids
        row = {
            "correct": stats["total_correct"],
            "seconds": stats["total_seconds"],
            "jobs": stats["correct"],
            "retention": None,
            "long_content": None,
            "inputs": stats["sources"],
        }
        retention = OUT / "retention" / (arm + ".json")
        if retention.exists():
            summary = read(retention)["summary"]
            row["retention"] = {
                f: summary[f]["nll"] - base[f]["nll"]
                for f in ("books", "documentation")
            }
            row["inputs"][str(retention)] = digest(retention)
        long = OUT / "content/development/thinking-long" / (arm + ".json")
        if long.exists():
            data = read(long)
            row["long_content"] = sum(v["visible_content_screen"] for v in data["by_family"].values())
            row["inputs"][str(long)] = digest(long)
        rows[arm] = row
    qualified = {
        a: r
        for a, r in rows.items()
        if r["retention"] is not None and max(r["retention"].values()) <= 0.1
    }
    save(
        destination / "portfolio-frontier.json",
        {
            "enrollment": digest(ENROLLMENT),
            "rows": rows,
            "unrestricted": frontier(rows),
            "retention_qualified": frontier(qualified),
            **({"missing_workload":incomplete} if operands else {}),
            "jobs": 340,
            "requests": 688,
        },
    )
    print("All:", frontier(rows), "Retention-qualified:", frontier(qualified))


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--enroll", action="store_true")
    cli.add_argument("--operands", action="store_true")
    args = cli.parse_args()
    enroll() if args.enroll else main(args.operands)
