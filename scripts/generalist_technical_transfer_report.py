"""Compare completed and incomplete authored work orders and manual transfer jobs."""

from collections import defaultdict

from loopqwen.io import digest, read, save
from scripts.generalist_audio_work_order import FOLDER as AUDIO
from scripts.generalist_calculator_results import correct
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
    save(
        FOLDER / "transfer.json",
        {
            "arms": arms,
            "parent_audio": digest(AUDIO / (PARENT + ".json")),
            "manual_nll_mixed_minus_book": changes,
            "worker_seconds": {
                group: sum(
                    r["seconds"] for r in charges if r.get("additional_budget") == group
                )
                for group in ("technical-installed-audio", "technical-manual-transfer")
            },
            "evaluation_tranche_seconds": sum(
                r["seconds"] for r in charges if r["stage"] == "eval"
            ),
            "scope": "One WAV work order and two GNU manual lineages, all open development sources. No selection from these examples. Each manual's six altered-return or verified-return responses across the two sources are correlated with the six baseline responses.",
        },
    )


if __name__ == "__main__":
    main()
