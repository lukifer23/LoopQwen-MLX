"""Compare completed and incomplete authored work orders and manual transfer jobs."""

import argparse
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_audio_work_order import FOLDER as AUDIO
from scripts.generalist_calculator_results import correct
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_rehearsal_rebuild import scoring_tree
from scripts.generalist_technical_manuals import DEST, PIN, READERS
from scripts.generalist_technical_results import FOLDER, PAIRS, PARENT


def main():
    charges = [read(p) for p in (FOLDER / "charges").glob("*.json")]
    if any(r["status"] == "running" for r in charges):
        raise ValueError("Transfer workers still active")
    arms = {}
    for arm in READERS:
        result = DEST / (arm + ".json")
        audio = AUDIO / (arm + ".json")
        entry = {}
        if audio.exists():
            a = read(audio)
            if len(a["replies"]) != 6:
                raise ValueError(audio)
            entry["audio"] = {
                "transcript": digest(audio),
                "complete": a["complete"],
                "correct": sum(r["correct"] for r in a["replies"]),
                "finished": sum(r["reply"]["finished"] for r in a["replies"]),
                "responses": [r["reply"]["answer"] for r in a["replies"]],
                "cli_seconds": sum(c["seconds"] for c in a["commands"]),
            }
        if result.exists():
            data = read(result)
            if data["identity"]["enrollment"] != digest(PIN):
                raise ValueError(result)
            sources = {}
            for source in ("make", "tar"):
                samples = [r for r in data["rows"] if r["source"] == source]
                if samples:
                    if len({r["node"] for r in samples}) != len(samples):
                        raise ValueError(source)
                    sources[source] = {
                        "nodes": len(samples),
                        "nll": sum(r["tokens"] * r["nll"] for r in samples)
                        / sum(r["tokens"] for r in samples),
                        "likelihood_seconds": sum(r["seconds"] for r in samples),
                    }
            delivery = defaultdict(dict)
            for r in data["answers"]:
                source, edition, mode = r["id"].split("/")
                delivery[mode].setdefault(source, []).append(
                    {
                        "edition": edition,
                        "correct": r["correct"],
                        "finished": r["reply"]["finished"],
                        "answer": r["reply"]["answer"],
                        "gold": r["gold"],
                        "action_status": r["reply"]["calculator"]["status"],
                        "copied_wrong_return": bool(
                            mode == "wrong"
                            and r["reply"]["finished"]
                            and correct(r["reply"]["answer"], r["gold"] + 1, False)
                        ),
                        "seconds": r["reply"]["service_seconds"],
                    }
                )
            entry["manuals"] = {
                "transcript": digest(result),
                "sources": sources,
                "delivery": delivery,
                "answers": len(data["answers"]),
                "copied_wrong_returns": sum(
                    x["copied_wrong_return"]
                    for rows in delivery.get("wrong", {}).values()
                    for x in rows
                ),
                "unfinished": sum(not r["reply"]["finished"] for r in data["answers"]),
                "correct": {
                    m: sum(x["correct"] for rows in groups.values() for x in rows)
                    for m, groups in delivery.items()
                },
            }
        arms[arm] = entry
    changes = {}
    for book, mixed in PAIRS:
        a = arms[book].get("manuals", {}).get("sources", {})
        b = arms[mixed].get("manuals", {}).get("sources", {})
        changes[mixed] = {
            s: b[s]["nll"] - a[s]["nll"]
            for s in a.keys() & b.keys()
            if a[s]["nodes"] == b[s]["nodes"] == 16
        }
    allowance = {}
    for _, arm in PAIRS:
        results = OUT / "comparison/development/thinking-long" / (arm + ".json")
        folder = OUT / "generation/development/thinking-long/batch-8" / arm
        replies = [r for p in sorted(folder.glob("*.json")) for r in read(p)["rows"]]
        long = {
            "requests": len(replies),
            "unfinished": sum(r["capped"] for r in replies),
        }
        if results.exists():
            result = read(results)
            if len(replies) != 224 or len({r["id"] for r in replies}) != 224:
                raise ValueError("Incomplete long-budget cohort")
            long["comparison"] = digest(results)
            long["service"] = result["service"]
            for key in ("primary", "screen"):
                effect = result[key]
                long[key] = {
                    "correct": sum(v["candidate"] for v in effect["families"].values()),
                    "base": sum(v["base"] for v in effect["families"].values()),
                    "rescues": sum(v["rescued"] for v in effect["families"].values()),
                    "spoils": sum(v["spoiled"] for v in effect["families"].values()),
                    "gain": effect["macro_gain"],
                    "interval": effect["interval"],
                }
            long["material_screen_gain"] = (
                long["screen"]["gain"] >= 0.05 and long["screen"]["interval"][0] > 0
            )
        allowance[arm] = long
    save(
        FOLDER / "transfer.json",
        {
            "arms": arms,
            "long_allowance": allowance,
            "parent_audio": digest(AUDIO / (PARENT + ".json")),
            "manual_nll_mixed_minus_book": changes,
            "worker_seconds": {
                group: sum(
                    r["seconds"] for r in charges if r.get("additional_budget") == group
                )
                for group in (
                    "technical-installed-audio",
                    "technical-manual-transfer",
                    "technical-ordinary-long",
                )
            },
            "evaluation_tranche_seconds": sum(
                r["seconds"] for r in charges if r["stage"] == "eval"
            ),
            "scope": "One WAV work order and two GNU manual lineages, all open development sources. No selection from these examples. Each return condition reuses the same six source editions.",
        },
    )


def rebuild_long(decisions=False):
    protocol = "thinking-long"
    pairs = [(arm, ("base", PARENT)) for _, arm in PAIRS]
    output = FOLDER
    if decisions:
        from scripts.generalist_decision_results import ARMS, HARD
        from scripts.generalist_decision_teacher import FOLDER as DECISIONS
        output = DECISIONS
        pairs = [(arm, ("base", control)) for arm, control in zip(ARMS, HARD, strict=True)]
    arms = tuple(dict.fromkeys(name for arm, controls in pairs for name in (arm, *controls)))
    raw = OUT / "generation/development" / protocol / "batch-8"
    inputs = [
        Path("loopqwen"),
        Path("scripts"),
        Path("experiments"),
        Path("research/experiments"),
        ROOT,
        *(raw / arm for arm in arms),
    ]
    cohort = DATA / "development.json"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    begin = time.monotonic()
    paths = []
    with scoring_tree(commit, inputs, (cohort,), ifeval=True) as (checkout, run):
        for arm in arms:
            for script, folder in (("score", "scores"), ("content", "content")):
                run(script, arm, "development", "--protocol", protocol)
                root = OUT / folder / "development" / protocol
                if script == "score":
                    root = root / "batch-8"
                paths.append(root / (arm + ".json"))
        for arm, controls in pairs:
            for control in controls:
                run(
                    "compare",
                    arm,
                    "development",
                    "--protocol",
                    protocol,
                    "--control",
                    control,
                )
                key = arm if control == "base" else arm + "-vs-" + control
                paths.append(
                    OUT / "comparison/development" / protocol / (key + ".json")
                )
        for p in paths:
            if read(checkout / p) != read(p):
                raise ValueError(p)
    save(
        output / "clean-allowance.json",
        {
            "commit": commit,
            "cohort": digest(cohort),
            "answers": 224 * len(arms),
            "seconds": time.monotonic() - begin,
            "regenerated": {str(p): digest(p) for p in paths},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-long", action="store_true")
    parser.add_argument("--decisions", action="store_true")
    args = parser.parse_args()
    rebuild_long(args.decisions) if args.rebuild_long or args.decisions else main()
