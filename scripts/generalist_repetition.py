"""Profile the same repeated eight-token phrase before and after the thought boundary."""

import argparse
from collections import defaultdict

from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, OUT, ROOT, lines
from scripts.generalist_stalls import CLOSE, trigger


def measure(ids):
    cut = ids.index(CLOSE) if CLOSE in ids else len(ids)
    result = {}
    for part, tokens in (("work", ids[:cut]), ("visible", ids[cut + 1 :])):
        # The registered trigger reserves eight further positions. Here profiling
        # is retrospective and may include the final position of the segment.
        pos = trigger(tokens, len(tokens) + 8)
        result[part] = {"tokens": len(tokens), "first_trigger": pos}
    return result


def snapshot(arm, protocol):
    if arm == "trajectory-training":
        data = DATA / "trajectory.jsonl"
        if digest(data) != read(ROOT / "trajectory-data.json")["sha256"]:
            raise ValueError(data)
        records = [
            {"id": r["prompt_hash"], "family": r["family"], **measure(r["a"])}
            for r in lines(data)
            if r["boundary"] is not None
        ]
        destination = OUT / "repetition/trajectory-training.json"
    else:
        ds = read(DATA / "development.json")
        folder = OUT / "generation/development" / protocol / "batch-8" / arm
        records = [
            {
                "id": r["id"],
                "family": r["family"],
                "capped": r["capped"],
                **measure(r["ids"]),
            }
            for p in sorted(folder.glob("*.json"))
            for r in read(p)["rows"]
        ]
        if [r["id"] for r in records] != [r["id"] for r in ds]:
            raise ValueError("Incomplete development run")
        destination = OUT / "repetition" / protocol / (arm + ".json")
    summary = defaultdict(dict)
    for family in {"all", *(r["family"] for r in records)}:
        selected = [r for r in records if family == "all" or family == r["family"]]
        summary[family]["n"] = len(selected)
        for part in ("work", "visible"):
            flag = [r for r in selected if r[part]["first_trigger"] is not None]
            summary[family][part] = {
                "flagged": len(flag),
                "remaining_tokens_after_first_flag": sum(
                    r[part]["tokens"] - r[part]["first_trigger"] for r in flag
                ),
                "capped": sum(r["capped"] for r in flag)
                if arm != "trajectory-training"
                else None,
            }
    save(
        destination,
        {
            "scope": "Overlapping occurrences of one eight-token sequence at least three times in a 64-token window within one segment. Legitimate list structure can repeat; this diagnostic alone does not grade answer quality.",
            "summary": dict(sorted(summary.items())),
            "records": records,
        },
    )
    print(arm, protocol, summary["all"], summary.get("instruction-following"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arm")
    cli.add_argument(
        "--protocol", default="thinking", choices=("thinking", "thinking-long")
    )
    a = cli.parse_args()
    snapshot(a.arm, a.protocol)
