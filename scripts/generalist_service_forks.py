"""Use two later questions and one revision to test selection of actual service records."""

import argparse
import gzip
import hashlib
import json
import sqlite3
import time
from collections import Counter, defaultdict
from contextlib import closing
from copy import deepcopy

from mlx_lm.tokenizer_utils import load

from loopqwen.generalist_cli import prompt_ids
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from loopqwen.research.table_worlds import canonical, present
from scripts.generalist_delivery_data import SOURCE
from scripts.generalist_delivery_pairs import ACTORS, FOLDER
from scripts.generalist_material import DATA, OUT, ROOT

SPLIT = "service-forks"
PIN = ROOT / (SPLIT + ".json")
DESIGN = ROOT / (SPLIT + ".md")
PUBLIC = DATA / (SPLIT + ".json")
WORLDS = FOLDER / "service-forks.json"


def lookup(document, key, identity, field):
    rows = [r for r in json.loads(document)["offers"] if r.get(key) == identity]
    if len(rows) != 1:
        raise ValueError("Ambiguous identity")
    return str(rows[0][field])


def sql_lookup(document, key, identity, field):
    with closing(sqlite3.connect(":memory:")) as db:
        rs = db.execute(
            "SELECT json_extract(value, ?) FROM json_each(?, '$.offers') WHERE json_extract(value, ?) = ?",
            ("$." + field, document, "$." + key, identity),
        ).fetchall()
    if len(rs) != 1:
        raise ValueError("Ambiguous SQL lookup")
    return str(rs[0][0])


def enroll():
    source = SOURCE / "withheld.json.gz"
    if digest(source) != read(SOURCE / "qualification.json")["withheld"]:
        raise ValueError(source)
    with gzip.open(source, "rt") as f:
        pairs = json.load(f)["services"]
    tok = load(local_snapshot())
    worlds = []
    exclusions = {}
    rows = []
    timing = Counter()
    for pair in pairs:
        s, t = pair
        ids = [v["id"] for v in pair]
        if s["method"] != t["method"]:
            raise ValueError("Different services")
        support = [v["supports"][0] for v in pair]
        source_rows = [
            v["observation"][h["result_index"]]
            for v, h in zip(pair, support, strict=True)
        ]
        common = support[0]["fields"].keys() & support[1]["fields"].keys()
        distinct = [
            k
            for k in common
            if canonical(source_rows[0][k]) != canonical(source_rows[1][k])
        ]
        if len(distinct) < 2:
            exclusions["/".join(ids)] = "fewer than two distinguishing attested fields"
            continue

        def priority(k, source_row=source_rows[0]):
            return (
                not (
                    k.endswith("name")
                    or k
                    in {"airlines", "pickup_location", "from_station", "venue", "city"}
                ),
                not any(c.isalpha() for c in str(source_row[k])),
                k,
            )

        key, *fields = sorted(distinct, key=priority)
        i = len(worlds)
        edited = i % 2
        alternatives = {}
        for field in fields:
            originals = {canonical(r[field]) for r in source_rows}
            alternatives[field] = sorted(
                {
                    str(r[field])
                    for transcript in pair
                    for r in transcript["observation"]
                    if r.get(field) is not None and canonical(r[field]) not in originals
                }
            )
        field = min(fields, key=lambda f: (not alternatives[f], f))
        replacement = (
            alternatives[field][0]
            if alternatives[field]
            else source_rows[1 - edited][field]
        )
        order = (0, 1) if (i // 2) % 2 == 0 else (1, 0)
        ordered = [source_rows[j] for j in order]
        old = {"service": s["method"], "offers": ordered}
        new = deepcopy(old)
        new["offers"][order.index(edited)][field] = replacement
        documents = [
            json.dumps(d, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            for d in (old, new)
        ]
        group = hashlib.sha256("\n".join(ids).encode()).hexdigest()[:20]
        if json.loads(documents[0]) == json.loads(documents[1]):
            raise ValueError("Missing intervention")
        gold = {}
        cost = {}
        shortcut = defaultdict(dict)
        for edition, doc in enumerate(documents):
            rendered = json.loads(doc)
            for fork in range(2):
                ident = source_rows[fork][key]
                k = f"{group}/{edition}/{fork}"
                begin = time.perf_counter_ns()
                direct = lookup(doc, key, ident, field)
                ms = (time.perf_counter_ns() - begin) / 1e6
                begin = time.perf_counter_ns()
                independent = sql_lookup(doc, key, ident, field)
                sql_ms = (time.perf_counter_ns() - begin) / 1e6
                if direct != independent:
                    raise ValueError("Interpreters differ")
                cost[k] = {"keyed_ms": ms, "sqlite_ms": sql_ms}
                for label, x in cost[k].items():
                    timing[label] += x
                gold[k] = direct
                for method, value in (
                    ("first", rendered["offers"][0][field]),
                    ("last", rendered["offers"][-1][field]),
                    ("stale", source_rows[fork][field]),
                ):
                    shortcut[method][k] = present(str(value), direct)
                desc = field.replace("_", " ")
                prompt = (
                    f"Here is the service shortlist.\n{doc}\n\nFor the offer with {key.replace('_', ' ')} "
                    f"listed as {ident}, what is the {desc}? Give just the value."
                )
                rows.append(
                    {
                        "id": k,
                        "group": group,
                        "family": "service-shortlist",
                        "cap": 192,
                        "prompt": prompt,
                        "prompt_ids": prompt_ids(tok, prompt, False),
                    }
                )
        if sum(gold[f"{group}/0/{j}"] != gold[f"{group}/1/{j}"] for j in (0, 1)) != 1:
            raise ValueError("Expected exactly one affected decision")
        worlds.append(
            {
                "group": group,
                "source_ids": ids,
                "method": s["method"],
                "records": documents,
                "document_sha256": [
                    hashlib.sha256(d.encode()).hexdigest() for d in documents
                ],
                "key": key,
                "field": field,
                "identities": [r[key] for r in source_rows],
                "edited_fork": edited,
                "collision_after_edit": not alternatives[field],
                "gold": gold,
                "shortcuts": shortcut,
            }
        )
    if len(worlds) + len(exclusions) != 24:
        raise ValueError("Missing source")
    rows.sort(key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    save(PUBLIC, rows)
    save(WORLDS, worlds)
    methods = {
        m: sum(all(w["shortcuts"][m].values()) for w in worlds)
        for m in ("first", "last", "stale")
    }
    save(
        PIN,
        {
            "design": digest(DESIGN),
            "source": digest(source),
            "sha256": digest(PUBLIC),
            "worlds": digest(WORLDS),
            "requests": len(rows),
            "groups": len(worlds),
            "exclusions": exclusions,
            "collision_after_edit": sum(w["collision_after_edit"] for w in worlds),
            "complete": {
                **methods,
                "executed_keyed": len(worlds),
                "executed_sqlite": len(worlds),
            },
        },
    )
    save(
        FOLDER / "service-fork-cost.json",
        {
            "worlds": digest(WORLDS),
            "calls_per_method": len(rows),
            "milliseconds": timing,
            "scope": "parse and select from serialized bytes, including fresh in-memory SQLite connection per lookup",
        },
    )
    print(read(PIN)["complete"], timing)


def score(arm, protocol="thinking"):
    pin = read(PIN)
    if (
        digest(PUBLIC) != pin["sha256"]
        or digest(WORLDS) != pin["worlds"]
        or digest(DESIGN) != pin["design"]
    ):
        raise ValueError("Different service worlds")
    worlds = read(WORLDS)
    requests = read(PUBLIC)
    gold = {k: v for w in worlds for k, v in w["gold"].items()}
    per = {}
    inputs = {}
    seconds = 0.0
    for start in range(0, len(requests), 8):
        path = (
            OUT / "generation" / SPLIT / protocol / "batch-8" / arm / f"{start:04}.json"
        )
        b = read(path)
        inputs[path.name] = digest(path)
        if b["identity"]["cohort"] != pin["sha256"] or [r["id"] for r in b["rows"]] != [
            r["id"] for r in requests[start : start + 8]
        ]:
            raise ValueError(path)
        seconds += b["batch_seconds"]
        for r in b["rows"]:
            k = r["id"]
            per[k] = {
                "visible": r["visible"],
                "capped": r["capped"],
                "correct": not r["capped"] and present(r["visible"], gold[k]),
            }
    complete = {w["group"]: all(per[k]["correct"] for k in w["gold"]) for w in worlds}
    save(
        (
            FOLDER / "service-forks"
            if protocol == "thinking"
            else FOLDER / "service-budget" / protocol
        )
        / (arm + ".json"),
        {
            "inputs": inputs,
            "worlds": pin["worlds"],
            "seconds": seconds,
            "rows": per,
            "complete": complete,
        },
    )
    print(arm, sum(complete.values()), len(complete), seconds)


def compare(controls_only=False):
    from scripts.generalist_calculator_results import paired

    worlds = read(WORLDS)
    expected = {q: w for w in worlds for q in w["gold"]}
    actors = ACTORS[:2] if controls_only else ACTORS
    counts, groups, inputs = {}, {}, {}
    for actor in actors:
        path = FOLDER / "service-forks" / (actor + ".json")
        measured = read(path)
        if (
            measured["worlds"] != digest(WORLDS)
            or measured["rows"].keys() != expected.keys()
        ):
            raise ValueError("Different source transcript pairs")
        flags = {}
        summary = Counter()
        for q, r in measured["rows"].items():
            w = expected[q]
            if r["correct"] != (
                not r["capped"] and present(r["visible"], w["gold"][q])
            ):
                raise ValueError(q)
            role = (
                "affected" if int(q.rsplit("/", 1)[1]) == w["edited_fork"] else "stable"
            )
            summary[role + "_correct"] += r["correct"]
            summary[role + "_requests"] += 1
            summary["capped"] += r["capped"]
        for w in worlds:
            flags[w["group"]] = all(measured["rows"][q]["correct"] for q in w["gold"])
        if flags != measured["complete"]:
            raise ValueError("Four-answer totals changed")
        summary.update({"groups": len(flags), "complete": sum(flags.values())})
        counts[actor] = {**summary, "seconds": measured["seconds"]}
        groups[actor] = flags
        inputs[actor] = digest(path)
    shortcuts = {
        method: sum(all(w["shortcuts"][method].values()) for w in worlds)
        for method in worlds[0]["shortcuts"]
    }
    records = {
        "worlds": digest(WORLDS),
        "counts": counts,
        "shortcuts": shortcuts,
        "inputs": inputs,
        "comparisons": {
            a + "-vs-" + b: paired(groups[a], groups[b])
            for i, a in enumerate(actors)
            for b in actors[:i]
        },
    }
    save(
        FOLDER
        / (
            "service-fork-controls.json"
            if controls_only
            else "service-fork-comparison.json"
        ),
        records,
    )
    print(counts, shortcuts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("enroll", "score", "compare", "controls"))
    p.add_argument("--arm", choices=ACTORS)
    args = p.parse_args()
    if args.action == "enroll":
        enroll()
    elif args.action in {"compare", "controls"}:
        compare(controls_only=args.action == "controls")
    elif args.arm:
        score(args.arm)
    else:
        p.error("score requires --arm")
