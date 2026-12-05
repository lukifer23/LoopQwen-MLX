"""Apply the registered one-cell revision rule to complete frozen native outputs."""

import tempfile
import time
from collections import Counter
from pathlib import Path

from loopqwen import revision_calculation as cache
from loopqwen.io import digest, read, save
from loopqwen.procedure_cli import ingest
from scripts.generalist_calculator_data import PANEL
from scripts.generalist_calculator_results import ACTORS, FOLDER, correct, paired
from scripts.generalist_calculator_transfer import SPLIT, TRANSFER
from scripts.generalist_material import ROOT

DESIGN = ROOT / "revision-calculation.md"
DEST = FOLDER / "revision-reuse"


def native_release(arm, split):
    sources = read(FOLDER / split / (arm + ".json"))["raw"]
    identities = set()
    for name, sha in sources.items():
        path = Path(name)
        if digest(path) != sha:
            raise ValueError("Changed raw generation: " + name)
        identities.add(read(path)["identity"]["model"])
    if len(identities) != 1:
        raise ValueError("Expected one frozen model identity per condition")
    return identities.pop()


def panel(arm, split, worlds):
    reference = FOLDER / "agreement" / split / (arm + ".json")
    report = read(reference)
    cases = {r["id"]: r for r in report["rows"]}
    if len(cases) != len(report["rows"]):
        raise ValueError("Duplicate native responses")
    groups = {}
    fresh = {}
    stats = Counter()
    rows = []
    release = native_release(arm, split)
    began = time.perf_counter()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        document = root / "exhibit.txt"
        for w in read(worlds)["worlds"]:
            pair = []
            labels = []
            for edition in (0, 1):
                forks = w["forks"][edition * 2 : edition * 2 + 2]
                public = [f["prompt"].rsplit("\n\n", 1) for f in forks]
                if public[0][0] != public[1][0]:
                    raise ValueError(
                        "Different serialized evidence for neighboring query"
                    )
                document.write_text(public[0][0])
                rev = ingest(root / "sources", document, labels[0] if edition else None)
                labels.append(rev["revision"])
                for f, (_, question) in zip(forks, public, strict=True):
                    key = f"{w['id']}/{edition}/{f['query']}"
                    r = cases.pop(key)
                    if (r["gold"], r["id"]) != (f["gold"], key):
                        raise ValueError(key)
                    value = r["choices"]["grounded"]
                    before = value
                    result = None
                    identity = cache.key(
                        labels[edition],
                        question,
                        release,
                        report["inputs"]["data/generalist/exhibit-examples.sqlite"],
                        192,
                    )
                    if edition and r["retrieval"]["method"] != "named-cell":
                        original = {**identity, "revision": labels[0]}
                        saved = cache.restore(root / "cache", original)
                        if saved:
                            steps, _ = saved
                            tick = time.perf_counter_ns()
                            result = cache.rebind(
                                w["forks"][f["query"]]["prompt"], f["prompt"], steps
                            )
                            stats["rebind_ns"] += time.perf_counter_ns() - tick
                            if result:
                                value = result["answer"]
                                stats["amended_decodes_avoided"] += 1
                    steps = (
                        result["steps"]
                        if result
                        else r["native_plan"]["steps"]
                        if r["grounded"]
                        else None
                    )
                    if steps:
                        stats["cache_bytes_written"] += cache.store(
                            root / "cache", identity, steps
                        )
                    prior = correct(before, f["gold"], not f["query"])
                    now = correct(value, f["gold"], not f["query"])
                    if prior != r["flags"]["grounded"]:
                        raise ValueError("Fresh comparator changed")
                    stats["rescued_requests"] += now and not prior
                    stats["spoiled_requests"] += prior and not now
                    rows.append(
                        dict(
                            id=key,
                            unit=r["unit"],
                            revision=labels[edition],
                            reference_answer=before,
                            answer=value,
                            gold=f["gold"],
                            correct=now,
                            fresh_correct=prior,
                            reuse=result,
                        )
                    )
                    pair.append((r["unit"], prior, now))
            if len(pair) != 4 or len({v[0] for v in pair}) != 1:
                raise ValueError("Four matched forks required")
            unit = pair[0][0]
            if unit in groups:
                raise ValueError("Repeated source")
            fresh[unit] = all(r[1] for r in pair)
            groups[unit] = all(r[2] for r in pair)
        stats["serialized_cache_bytes"] = sum(
            p.stat().st_size for p in (root / "cache").glob("*.json")
        )
    if cases or sum(fresh.values()) != report["complete"]["grounded"]:
        raise ValueError("Incomplete replay")
    record = dict(
        design=digest(DESIGN),
        reference=digest(reference),
        worlds=digest(worlds),
        stats=stats,
        fresh=sum(fresh.values()),
        revised=sum(groups.values()),
        groups=len(groups),
        effect=paired(groups, fresh),
        cpu_replay_seconds=time.perf_counter() - began,
        rows=rows,
    )
    save(DEST / split / (arm + ".json"), record)
    print(
        split,
        arm,
        record["fresh"],
        record["revised"],
        dict(stats),
        record["effect"],
        flush=True,
    )


if __name__ == "__main__":
    for split, worlds in (("exhibits", PANEL), (SPLIT, TRANSFER)):
        for arm in ACTORS:
            panel(arm, split, worlds)
