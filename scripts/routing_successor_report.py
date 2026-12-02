"""Group-matched R1 estimates, token timestamps and equal-time answer policies."""

from collections import Counter, defaultdict
import numpy as np
from loopqwen.io import read, save
from scripts.paired_successor_report import ci
from scripts.routing_successor_data import OUT, rows


def main():
    arms = ("base", "k1", "k2", "k2-off")
    ds = {
        a: [read(p) for p in sorted((OUT / "stock-confirmation" / a).glob("*.json"))]
        for a in arms
    }
    assert ds["k2"] and all(
        [r["id"] for r in ds[a]] == [r["id"] for r in ds["k2"]] for a in arms
    )
    result = {}
    for split in ("primary", "unseen", "wording"):
        sub = {a: [r for r in rs if r["split"] == split] for a, rs in ds.items()}
        summary = {}
        correctness = {}
        deadlines = [r["results"]["answer"]["seconds"] for r in sub["k2"]]
        groups = [r["group"] for r in sub["k2"]]
        for a, rs in sub.items():
            for mode in rs[0]["results"]:
                pred = [r["results"][mode] for r in rs]
                correct = [r["correct"] for r in pred]
                intime = [r["seconds"] <= t for r, t in zip(pred, deadlines)]
                summary[a + "/" + mode] = dict(
                    n=len(pred),
                    correct=sum(correct),
                    valid=sum(p["pick"] is not None for p in pred),
                    completed_by_deadline=sum(
                        ok and r["pick"] is not None for ok, r in zip(intime, pred)
                    ),
                    correct_by_deadline=sum(ok and c for ok, c in zip(intime, correct)),
                    cap=sum(p["stop"] == "length" for p in pred),
                    seconds=sum(p["seconds"] for p in pred),
                    mean_tokens=float(np.mean([len(p["ids"]) for p in pred])),
                    trace_correct=sum(p["trace_exact"] for p in pred),
                    first_incorrect=dict(
                        Counter(
                            "absent" if not r["trace"] else str(r["first_wrong"])
                            for r in pred
                        )
                    ),
                )
                correctness[a + "/" + mode] = correct
                correctness[a + "/" + mode + "/deadline"] = [
                    ok and c for ok, c in zip(intime, correct)
                ]
        differences = {}
        for other in (
            "base/answer",
            "k1/answer",
            "k2-off/answer",
            "k1/trace",
            "k1/answer/deadline",
            "k1/trace/deadline",
        ):
            by = defaultdict(list)
            for g, a, b in zip(groups, correctness["k2/answer"], correctness[other]):
                by[g].append(int(a) - int(b))
            # Cluster bootstrap groups with all their renders; ratio retains member weighting.
            data = np.array([[sum(d), len(d)] for d in by.values()])
            rng = np.random.default_rng(41039)
            boots = data[rng.integers(0, len(data), (10000, len(data)))].sum(axis=1)
            bounds = 100 * np.quantile(boots[:, 0] / boots[:, 1], [0.025, 0.975])
            differences[other] = dict(
                points=100 * data[:, 0].sum() / data[:, 1].sum(),
                lo=float(bounds[0]),
                hi=float(bounds[1]),
                groups=len(data),
            )
        result[split] = dict(summary=summary, k2_minus=differences)
    result["relabel"] = {}
    pairs = {r["id"]: r for r in rows("relabel")}
    for arm in arms:
        originals = {r["id"]: r["results"]["answer"] for r in ds[arm]}
        edited = [read(f) for f in (OUT / "stock-relabel" / arm).glob("*.json")]
        assert len(edited) == 12
        equivariant = both = 0
        for r in edited:
            item = pairs[r["id"]]
            orig = originals[item["source"]]
            edit = r["results"]["answer"]
            # The permutation maps each originally printed label to its successor.
            new_labels = item["instance"]["nodes"]
            old_labels = new_labels[-1:] + new_labels[:-1]
            mapping = dict(zip(old_labels, new_labels))
            equivariant += (
                orig["pick"] in mapping and mapping[orig["pick"]] == edit["pick"]
            )
            both += orig["correct"] and edit["correct"]
        result["relabel"][arm] = {
            "worlds": len(edited),
            "equivariant": equivariant,
            "both_correct": both,
            "edited_correct": sum(r["results"]["answer"]["correct"] for r in edited),
        }
    result["head_correction"] = {}
    for tag in ("development", "confirmation"):
        changed = correctness = count = 0
        for file in (OUT / tag / "base").glob("*.json"):
            old = read(file)["results"]
            new = read(OUT / ("stock-" + tag) / "base" / file.name)["results"]
            for mode in old:
                count += 1
                changed += old[mode]["ids"] != new[mode]["ids"]
                correctness += old[mode]["correct"] != new[mode]["correct"]
        result["head_correction"][tag] = {
            "requests": count,
            "changed_decodes": changed,
            "changed_correctness": correctness,
        }
    save(OUT / "result.json", result)


if __name__ == "__main__":
    main()
