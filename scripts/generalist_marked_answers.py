"""Regrade explicit final-answer lines separately from the frozen training verifier."""

import argparse
import re
from collections import Counter

from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_mine import judgment

MARKER = re.compile(r"^(?:final\s+)?answer\s*:\s*(.+)$", re.IGNORECASE)


def final_value(family, visible, gold):
    lines = [
        s.strip().replace("**", "") for s in visible.strip().splitlines() if s.strip()
    ]
    if not lines:
        return None
    final = MARKER.fullmatch(lines[-1])
    if not final:
        return None
    value = final[1].strip()
    earlier = [m[1].strip() for line in lines[:-1] if (m := MARKER.fullmatch(line))]
    if any(v.casefold() != value.casefold() for v in earlier):
        return None
    decision = judgment(family, value, gold)
    return (value, decision) if decision is not None else None


def analyze(arm, protocol):
    cohort = DATA / "training-errors.json"
    cohort_hash = digest(cohort)
    if cohort_hash != read(ROOT / "training-errors.json")["sha256"]:
        raise ValueError("Changed acquisition cohort")
    gold = read(cohort)
    directory = OUT / "generation/training-errors" / protocol / "batch-8" / arm
    batches = sorted(directory.glob("*.json"))
    rows = []
    seconds = 0.0
    for path in batches:
        batch = read(path)
        if (
            batch["identity"]["cohort"] != cohort_hash
            or batch["identity"]["protocol"] != protocol
        ):
            raise ValueError(path)
        seconds += batch["batch_seconds"]
        rows.extend(batch["rows"])
    results = []
    counts = Counter()
    for item, row in zip(gold, rows, strict=True):
        if item["id"] != row["id"] or item["family"] != row["family"]:
            raise ValueError("Misaligned acquisition")
        family = item["family"]
        prior = None
        marked = None
        if row["visible"] and not row["capped"]:
            prior = judgment(family, row["visible"], item["gold"])
            if prior is None:
                marked = final_value(family, row["visible"], item["gold"])
        result = marked[1] if marked else prior
        tag = "unknown" if result is None else "correct" if result else "wrong"
        rule = "original" if prior is not None else "marked" if marked else "unverified"
        counts[(family, rule, tag)] += 1
        results.append(
            {
                "id": row["id"],
                "family": family,
                "completed": not row["capped"],
                "visible": bool(row["visible"]),
                "rule": rule,
                "judgment": tag,
                "extracted": marked[0] if marked else None,
            }
        )
    out = {
        "cohort": cohort_hash,
        "batches": {p.name: digest(p) for p in batches},
        "scope": "Post-hoc diagnostic after observing zero whole-answer certifications for long Base. A completed visible response must end in a standalone Answer: or Final Answer: line. Repeated, disagreeing answer lines are rejected. The original strict unit, value and class checks grade the extracted text. This checks delivered values only. It does not validate the preceding reasoning and does not change the registered pair collection or any training corpus.",
        "seconds": seconds,
        "counts": {"/".join(k): v for k, v in sorted(counts.items())},
        "n": len(rows),
        "rows": results,
    }
    save(OUT / "marked-training-answers" / protocol / (arm + ".json"), out)
    print(arm, len(rows), counts)


def pair(arm, protocol, control, control_protocol):
    root = OUT / "marked-training-answers"
    paths = [
        root / mode / (name + ".json")
        for name, mode in ((arm, protocol), (control, control_protocol))
    ]
    a, b = map(read, paths)
    if a["cohort"] != b["cohort"] or a["n"] != 512 or b["n"] != 512:
        raise ValueError("Expected the same complete training enrollment")
    counts = Counter()
    records = []
    for new, old in zip(a["rows"], b["rows"], strict=True):
        if (new["id"], new["family"]) != (old["id"], old["family"]):
            raise ValueError("Mismatched teacher requests")
        counts[(new["family"], old["judgment"], new["judgment"])] += 1
        if {old["judgment"], new["judgment"]} == {"correct", "wrong"}:
            records.append(
                {
                    "id": new["id"],
                    "family": new["family"],
                    "first": old["judgment"],
                    "second": new["judgment"],
                }
            )
    out = {
        "control": [control, control_protocol],
        "candidate": [arm, protocol],
        "cohort": a["cohort"],
        "n": a["n"],
        "inputs": {str(p): digest(p) for p in paths},
        "counts_family_control_candidate": {
            "/".join(k): n for k, n in sorted(counts.items())
        },
        "disagreements": records,
        "scope": "Diagnostic labels only. Unknown responses retain their own category.",
    }
    save(
        root / protocol / (arm + "-vs-" + control + "-" + control_protocol + ".json"),
        out,
    )
    print("Judged disagreements", len(records))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arm")
    cli.add_argument("protocol", choices=("thinking", "thinking-long"))
    cli.add_argument("--against", nargs=2, metavar=("ARM", "PROTOCOL"))
    args = cli.parse_args()
    analyze(args.arm, args.protocol)
    if args.against:
        pair(args.arm, args.protocol, *args.against)
