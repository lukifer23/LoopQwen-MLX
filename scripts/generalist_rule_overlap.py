"""Audit the fitted specialist's actual exposures modulo signal and station renaming."""

import re
from collections import Counter, defaultdict
from itertools import permutations

from loopqwen.data.rulebook import STATES, parse_request
from loopqwen.io import digest, read, save
from scripts.generalist_procedure_transfer import COHORT, FOLDER, SPECIALIST
from scripts.procedure_layout import OUT as SOURCE_OUT
from scripts.procedure_layout import ROOT as SOURCE_DATA


def signatures(world, edition, query):
    """Canonical keys for an active table, a query and an ordered pair of editions."""
    letters = tuple(STATES)
    start, operations = parse_request(world["questions"][query])
    a, b = world["rules"]
    candidates = defaultdict(list)

    def table(rows, ordering, signals):
        return tuple(
            tuple(ordering.index(rows[s][letters.index(x)]) for x in ordering)
            for s in signals
        )

    for ordering in permutations(letters):
        for signals in permutations(range(2)):
            before = table(a, ordering, signals)
            after = table(b, ordering, signals)
            active = (before, after)[edition]
            fork = (
                ordering.index(start),
                tuple(signals.index(world["signals"].index(op)) for op in operations),
            )
            candidates["active_table"].append(active)
            candidates["table_and_request"].append((active, fork))
            candidates["both_editions"].append((before, after))
    return {key: min(values) for key, values in candidates.items()}


def lookup_input(document, question):
    """Read the public clauses, retaining only the latest edition for each signal."""
    tables = {}
    for line in document.splitlines()[1:]:
        signal, entries = line.removeprefix("On ").split(": ")
        pairs = dict(re.findall(r"([ABC]) becomes ([ABC])", entries))
        if set(pairs) != set(STATES) or set(pairs.values()) != set(STATES):
            raise ValueError("Incomplete public table")
        tables[signal] = pairs
    if len(tables) != 2:
        raise ValueError("Expected two public signals")
    start, operations = parse_request(question)
    return tables, start, operations


def lookup_key(tables, start, operations, signals, stations):
    """Render in the supplied order so an ordinary dictionary can match relabelings."""
    parts = [
        "".join(str(stations.index(tables[s][station])) for station in stations)
        for s in signals
    ]
    parts.append(str(stations.index(start)))
    parts.append("".join(str(signals.index(op)) for op in operations))
    return "/".join(parts)


def build_index(steps, lookup):
    entries = {}
    for r in steps:
        w = lookup[r["id"]]
        edition, query = r["edition"], r["query"]
        gold = w["answers"][edition][query]
        tables, start, ops = lookup_input(
            w["documents"][edition], w["questions"][query]
        )
        for stations in permutations(STATES):
            for signals in permutations(tables):
                key = lookup_key(tables, start, ops, signals, stations)
                value = stations.index(gold)
                if entries.setdefault(key, value) != value:
                    raise ValueError("Fitted targets conflict under renaming")
    return entries


def predict(entries, document, question):
    tables, start, ops = lookup_input(document, question)
    key = lookup_key(tables, start, ops, sorted(tables), STATES)
    return STATES[entries[key]] if key in entries else None


def audit():
    source = SOURCE_DATA / "rules-training.json"
    raw = read(source)
    lookup = {w["id"]: w for w in raw}
    release = read(SPECIALIST.with_suffix(".json"))
    if digest(source) != release["identity"]["data"]:
        raise ValueError("Wrong training corpus for this release")
    fits = sorted(
        (SOURCE_OUT / "rules-fit").glob("k1-*.json"), key=lambda p: read(p)["step"]
    )
    steps = []
    for p in fits:
        batch = read(p)
        if batch["identity"] != release["identity"]:
            raise ValueError(p)
        steps.extend(batch["records"])
    if [r["step"] for r in steps] != list(range(1, release["step"] + 1)):
        raise ValueError("Actual optimizer exposures are incomplete")
    index_path = FOLDER / "training-lookup-index.json"
    save(index_path, build_index(steps, lookup))
    entries = read(index_path)
    seen = defaultdict(set)
    for r in steps:
        keys = signatures(lookup[r["id"]], r["edition"], r["query"])
        for key, value in keys.items():
            seen[key].add(value)

    test = read(COHORT)["worlds"]
    test_docs = {d for w in test for d in w["documents"]}
    self_same = {d for w in raw for d in w["documents"]} & test_docs
    original = read(FOLDER / "result.json")["arms"]
    files = sorted(
        p for name in original for p in (FOLDER / "rules" / name).glob("*.json")
    )
    arms = defaultdict(dict)
    for path in files:
        for r in read(path)["rows"]:
            k = (r["world"], r["edition"], r["query"])
            if k in arms[path.parent.name]:
                raise ValueError(k)
            arms[path.parent.name][k] = r
    required = {(w["id"], e, q) for w in test for e in (0, 1) for q in (0, 1)}
    if any(set(rows) != required for rows in arms.values()):
        raise ValueError("Missing paired decisions")
    by_depth = defaultdict(Counter)
    decisions = defaultdict(lambda: defaultdict(Counter))
    overlap = []
    for w in test:
        count = by_depth[w["depth"]]
        count["worlds"] += 1
        n_seen = 0
        exposure = []
        recalled = []
        correct = []
        for e in (0, 1):
            for q in (0, 1):
                keys = signatures(w, e, q)
                hit = {key: value in seen[key] for key, value in keys.items()}
                count["active_tables_in_fitted_inputs"] += hit["active_table"]
                if e == q == 0:
                    count["edition_pairs_in_source_worlds"] += hit["both_editions"]
                n_seen += hit["table_and_request"]
                label = "seen" if hit["table_and_request"] else "unseen"
                exposure.append(label)
                guess = predict(entries, w["documents"][e], w["questions"][q])
                if (guess is not None) != hit["table_and_request"]:
                    raise ValueError(
                        "Public lookup disagrees with canonical world comparison"
                    )
                recalled.append(guess)
                correct.append(guess == w["answers"][e][q])
                for name, rows in arms.items():
                    row = rows[w["id"], e, q]
                    if row["gold"] != w["answers"][e][q]:
                        raise ValueError("Source and prediction keys disagree")
                    stats = decisions[name][w["depth"]]
                    stats[label + "_requests"] += 1
                    stats[label + "_correct"] += row["correct"]
        count["requests"] += 4
        count["matching_table_and_request"] += n_seen
        count["all_four_seen"] += n_seen == 4
        count["none_seen"] += n_seen == 0
        count["lookup_complete"] += all(correct)
        count["lookup_correct"] += sum(correct)
        count["lookup_abstained"] += recalled.count(None)
        overlap.append(
            {
                "world": w["id"],
                "requests_in_edition_query_order": exposure,
                "lookup_replies": recalled,
            }
        )
    result = {
        "training": digest(source),
        "release": digest(SPECIALIST),
        "cohort": digest(COHORT),
        "exposures": {str(p): digest(p) for p in fits},
        "raw_scores": {str(p): digest(p) for p in files},
        "lookup_index": {
            "sha256": digest(index_path),
            "bytes": index_path.stat().st_size,
            "keys": len(entries),
        },
        "optimizer_steps": len(steps),
        "repeated_rendered_documents": sorted(self_same),
        "unique_training_classes": {key: len(values) for key, values in seen.items()},
        "depth": by_depth,
        "decisions": decisions,
        "worlds": overlap,
        "scope": "An exposed active table and request agree up to simultaneous station renaming and signal exchange. This ignores rendering, obsolete clauses and whether training requested a path. Edition pairs refer to the source pool; each fit step used only one edition and one query. These comparisons measure structural overlap, not memorization.",
    }
    save(FOLDER / "training-overlap.json", result)
    print({d: dict(v) for d, v in by_depth.items()})


if __name__ == "__main__":
    audit()
