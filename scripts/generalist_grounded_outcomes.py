"""Attribute a grounded model's exact decisions to the paired matched outcomes on each request."""

import argparse
from collections import Counter, defaultdict

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, OUT
from scripts.generalist_seed_comparison import retained_lineages

NAMES = ("full", "answer", "grounded")
FOLDER = OUT / "grounded-work"


def training_exposure(horizon):
    folders = [OUT / "trajectory-fit", OUT / "trajectory-fit", FOLDER / "fit"]
    stems = ["trajectory-full-12031", "trajectory-answer-12031", "grounded-12031"]
    checked = read(FOLDER / "qualification.json")["independent_family_evidence"]
    steps = sorted(
        int(p.stem.rsplit("-", 1)[1]) for p in folders[0].glob(stems[0] + "-*.json")
    )
    archives = [
        [read(folder / f"{stem}-{stop}.json") for stop in steps if stop <= horizon]
        for folder, stem in zip(folders, stems, strict=True)
    ]
    parents = {pack["identity"]["parent"] for arm in archives for pack in arm}
    if len(parents) != 1:
        raise ValueError("The three fits used different parents")
    records = [[r for pack in arm for r in pack["records"]] for arm in archives]
    shared = (
        "hash",
        "family",
        "sequence",
        "work_projected",
        "answer_or_prose_supervised",
    )
    for full, answer, grounded in zip(*records, strict=True):
        if any(full[k] != answer[k] or full[k] != grounded[k] for k in shared):
            raise ValueError("Fitting exposure differs across objectives")
        expected = full["work_projected"]
        if (
            full["work_supervised"],
            answer["work_supervised"],
            grounded["work_supervised"],
        ) != (expected, 0, expected if full["family"] in checked else 0):
            raise ValueError("Reasoning exposure differs from its registered arm")
    if len(records[0]) != horizon:
        raise ValueError("Incomplete fitting horizon")
    return {
        "matched_updates": horizon,
        "shared_parent": parents.pop(),
        "sequence_positions": sum(r["sequence"] for r in records[0]),
        "answer_or_prose_positions": sum(
            r["answer_or_prose_supervised"] for r in records[0]
        ),
        "work_projected": sum(r["work_projected"] for r in records[0]),
        "arms": {
            name: {
                "optimizer_seconds": packs[-1]["seconds"],
                "work_supervised": sum(r["work_supervised"] for r in rs),
            }
            for name, packs, rs in zip(NAMES, archives, records, strict=True)
        },
    }


def source_sensitivity(rows):
    source = OUT / "source-exposure.json"
    keep, lineages = retained_lineages(rows, read(source)["splits"]["development"])
    family_differences = defaultdict(list)
    for (family, _), indices in lineages.items():
        values = np.array([[int(bit) for bit in rows[i]["outcome"]] for i in indices])
        family_differences[family].append((values[:, 2:] - values[:, :2]).mean(axis=0))
    draws = []
    means = []
    rng = np.random.default_rng(12031)
    for family in sorted(family_differences):
        differences = np.array(family_differences[family])
        n = len(differences)
        draws.append(differences[rng.integers(n, size=(12000, n))].mean(axis=1))
        means.append(differences.mean(axis=0))
    gains = np.mean(means, axis=0)
    intervals = np.quantile(np.mean(draws, axis=0), [0.025, 0.975], axis=0)
    return {
        "exposure_sha256": digest(source),
        "requests": len(keep),
        "lineages": len(lineages),
        "grounded_minus": {
            name: {"gain": float(gains[i]), "paired_interval": intervals[:, i].tolist()}
            for i, name in enumerate(NAMES[:2])
        },
    }


def load_decisions(arm, protocol):
    prefix = OUT / "scores/development" / protocol / "batch-8"
    p = prefix / (arm + ".json")
    scores = read(p)
    targets = {r["id"]: r for r in scores["rows"]}
    rows = {}
    identity = None
    paths = {}
    for path in sorted(
        (OUT / "generation/development" / protocol / "batch-8" / arm).glob("*.json")
    ):
        batch = read(path)
        paths[path.name] = digest(path)
        if identity is not None and identity != batch["identity"]:
            raise ValueError("Mixed native identities")
        identity = batch["identity"]
        for reply in batch["rows"]:
            key = reply["id"]
            scored = targets[key]
            if (
                key in rows
                or reply["group"] != scored["group"]
                or reply["capped"] != scored["capped"]
            ):
                raise ValueError("Unpaired model outputs")
            tokens = reply["ids"]
            boundary = tokens.index(248069) if 248069 in tokens else len(tokens)
            rows[key] = {
                "family": scored["family"],
                "group": scored["group"],
                "correct": scored["primary"],
                "capped": scored["capped"],
                "before_close": boundary,
                "generated": len(tokens),
                "visible": reply["visible"],
            }
    if (
        list(rows) != list(targets)
        or len(rows) != 224
        or identity["cohort"] != digest(DATA / "development.json")
    ):
        raise ValueError("Incomplete ordered development cohort")
    return rows, {
        "arm": arm,
        "scores_sha256": digest(p),
        "batches": paths,
        "identity": identity,
        "seconds": scores["seconds"],
    }


def analyze(horizon, protocol):
    arms = [f"trajectory-{m}-12031-{horizon}-q8" for m in ("full", "answer")] + [
        f"grounded-12031-{horizon}-q8"
    ]
    groups, sources = zip(*(load_decisions(a, protocol) for a in arms), strict=True)
    if not all(list(r) == list(groups[0]) for r in groups):
        raise ValueError("Input order differs across releases")
    rows = []
    families = defaultdict(Counter)
    lengths = {name: defaultdict(Counter) for name in NAMES}
    for key in groups[0]:
        triple = [r[key] for r in groups]
        family = triple[0]["family"]
        if len({(r["group"], r["family"]) for r in triple}) != 1:
            raise ValueError(key)
        outcome = "".join(str(int(r["correct"])) for r in triple)
        families[family][outcome] += 1
        for name, r in zip(NAMES, triple, strict=True):
            lengths[name][family].update(
                requests=1,
                before_close=r["before_close"],
                generated=r["generated"],
                capped=int(r["capped"]),
            )
        rows.append(
            {
                "id": key,
                "family": family,
                "group": triple[0]["group"],
                "outcome": outcome,
                "visible": dict(
                    zip(NAMES, [r["visible"] for r in triple], strict=True)
                ),
            }
        )
    total = sum(families.values(), Counter())
    summary = {
        "patterns": dict(total),
        "both_controls_wrong_new_right": total["001"],
        "both_controls_right_new_wrong": total["110"],
        "full_only_retained": [total["101"], total["101"] + total["100"]],
        "answer_only_retained": [total["011"], total["011"] + total["010"]],
        "two_control_oracle_ceiling": 224 - total["001"] - total["000"],
        "three_reader_oracle_ceiling": 224 - total["000"],
        "exact": {
            n: sum(r["correct"] for r in group.values())
            for n, group in zip(NAMES, groups, strict=True)
        },
    }
    dest = FOLDER / f"outcomes-{horizon}-{protocol}.json"
    save(
        dest,
        {
            "protocol": protocol,
            "order": NAMES,
            "sources": sources,
            "summary": summary,
            "training": training_exposure(horizon),
            "source_disjoint_lineage_sensitivity": source_sensitivity(rows),
            "family_patterns": families,
            "decode_tokens": lengths,
            "rows": rows,
            "scope": "Three fixed readers, one common parent and stream. Bit positions denote correct complete answers for full, answer-only and source-grounded supervision respectively. Oracle ceilings use answer keys and never choose a deployed answer. Before-close counts include every generated token when no closing marker is produced.",
        },
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("horizon", type=int, choices=(512, 2048))
    p.add_argument("protocol", choices=("thinking", "thinking-long"))
    analyze(**vars(p.parse_args()))
