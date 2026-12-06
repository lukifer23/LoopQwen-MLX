"""Locate copied evaluation-prompt passages in both requests and supervised responses."""

from array import array
from collections import Counter, defaultdict

from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, OUT, ROOT, lines


def audit(scale=False):
    key_width = 32
    stride = 1 if scale else 8
    index = defaultdict(list)
    held = {}
    pins = {}
    for split in ("development", "confirmation", "transfer", "field"):
        path = DATA / (split + ".json")
        pins[split] = digest(path)
        for item in read(path):
            key = split, item["id"]
            ids = item["prompt_ids"]
            held[key] = ids
            packed = array("I", ids).tobytes()
            for i in range(0, len(ids) - key_width + 1, stride):
                index[packed[4 * i : 4 * (i + key_width)]].append((key, i))
    reports = {}
    if scale:
        from scripts.generalist_service_scale_data import PIN, TRAIN

        inputs = [
            (
                "service-scale",
                TRAIN,
                read(PIN)["training"],
                ("compact", "a", "full_answer"),
            )
        ]
    else:
        inputs = []
        for name in ("training", "distill", "preferences-train", "trajectory"):
            stamp = {
                "training": "training",
                "distill": "distill-data",
                "trajectory": "trajectory-data",
            }.get(name)
            pin = (
                read(ROOT / (stamp + ".json"))["sha256"]
                if stamp
                else read(ROOT / "preference-data.json")["splits"]["train"]["sha256"]
            )
            inputs.append(
                (name, DATA / (name + ".jsonl"), pin, ("p", "a", "chosen", "rejected"))
            )
    for name, path, pin, parts in inputs:
        if digest(path) != pin:
            raise ValueError(path)
        hits = []
        total = Counter()
        for i, row in enumerate(read(path) if scale else lines(path)):
            for part in parts:
                if part not in row:
                    continue
                ids = row[part]
                packed = array("I", ids).tobytes()
                if len(packed) != 4 * len(ids):
                    raise ValueError("Expected 32-bit token representation")
                total[part] += len(ids)
                matches = {}
                # Compare exact bytes, then extend to recover the full copied span.
                for j in range(len(ids) - key_width + 1):
                    for key, k in index.get(packed[4 * j : 4 * (j + key_width)], ()):
                        old = matches.get(key)
                        if (
                            old
                            and j < old["training_start"] + old["tokens"]
                            and k - j == old["held_start"] - old["training_start"]
                        ):
                            continue
                        seq = held[key]
                        before = 0
                        while (
                            j > before
                            and k > before
                            and ids[j - before - 1] == seq[k - before - 1]
                        ):
                            before += 1
                        end = key_width
                        while (
                            j + end < len(ids)
                            and k + end < len(seq)
                            and ids[j + end] == seq[k + end]
                        ):
                            end += 1
                        if old is None or end + before > old["tokens"]:
                            matches[key] = {
                                "training_start": j - before,
                                "held_start": k - before,
                                "tokens": end + before,
                            }
                for key, match in matches.items():
                    hits.append(
                        {
                            "training_index": i,
                            "training_id": str(
                                row["source"]
                                if scale
                                else row.get("source_id", row.get("id"))
                            ),
                            "family": row.get("family", row.get("source")),
                            "part": part,
                            "split": key[0],
                            "held_id": key[1],
                            **match,
                        }
                    )
        reports[name] = {"sha256": pin, "tokens_scanned": dict(total), "matches": hits}
        print(
            name,
            len(hits),
            dict(Counter((r["part"], r["split"]) for r in hits)),
            flush=True,
        )
    save(
        (OUT / "service-scale" if scale else OUT) / "overlap.json",
        {
            "evaluation_sha256": pins,
            "indexed_width": key_width,
            "evaluation_stride": stride,
            "scope": "All 6,144 fitting requests and both sets of targets, separately. Every contiguous 32-token evaluation prompt window is indexed; reported matches are the longest contiguous span per training part and held request. Public text duplication does not establish answer leakage. Pretraining is outside the scan."
            if scale
            else "All available fitting rows, including rows beyond released training horizons. Each held prompt is indexed without reading its labels. Training request and target segments are scanned separately at every position. Every shared contiguous span of at least 39 tokens contains an indexed window. Records give the longest detected span per training segment and held request. Shorter, translated, paraphrased and upstream pretraining exposure can escape this check.",
            "corpora": reports,
        },
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", action="store_true")
    audit(parser.parse_args().scale)
