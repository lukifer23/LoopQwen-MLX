"""Measure the four-billion-parameter practical reader with its direct template."""

import argparse
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, OUT, ROOT

ARM = "strong-q4"
TRAINED = "preference-12031-2048-q8"


def frontier(all_complete=False):
    from scripts.generalist_compare import compare

    common = ("base", "instruct-q4", ARM, TRAINED)
    original = (
        *common,
        "base-q4",
        "base-q8",
        "preference-28019-2048-q8",
        "trajectory-full-12031-512-q8",
        "trajectory-answer-12031-512-q8",
        "grounded-12031-512-q8",
    )
    points = []
    ordered = None
    protocols = (("thinking", original), ("native-direct", common))
    excluded = {}
    if all_complete:
        protocols = [
            (
                policy,
                sorted(
                    p.name
                    for p in (
                        OUT / "generation/development" / policy / "batch-8"
                    ).iterdir()
                    if p.is_dir()
                ),
            )
            for policy in ("thinking", "native-direct")
        ]
        ordered = [r["id"] for r in read(DATA / "development.json")]
        cohort_sha = read(ROOT / "panels.json")["splits"]["development"]["sha256"]
    for protocol, arms in protocols:
        for arm in arms:
            p = OUT / "scores/development" / protocol / "batch-8" / (arm + ".json")
            c = OUT / "content/development" / protocol / (arm + ".json")
            raw = {}
            if all_complete:
                folder = OUT / "generation/development" / protocol / "batch-8" / arm
                files = sorted(folder.glob("*.json"))
                if len(files) < 28 or not p.exists() or not c.exists():
                    excluded[arm + "/" + protocol] = {
                        "batches": len(files),
                        "scored": p.exists(),
                        "content": c.exists(),
                    }
                    continue
                raw_ids = []
                seconds = 0.0
                for f in files:
                    b = read(f)
                    if (
                        b["identity"]["protocol"] != protocol
                        or b["identity"]["width"] != 8
                        or b["identity"]["cohort"] != cohort_sha
                    ):
                        raise ValueError(f)
                    raw[f.name] = digest(f)
                    raw_ids.extend(r["id"] for r in b["rows"])
                    seconds += b["batch_seconds"]
                if raw_ids != ordered:
                    raise ValueError("Generated request order differs")
            result, content = read(p), read(c)
            if all_complete and abs(result["seconds"] - seconds) > 1e-6:
                raise ValueError("Published service times differ from native batches")
            rows = result["rows"]
            ids = [r["id"] for r in rows]
            if len(set(ids)) != 224 or (ordered is not None and ids != ordered):
                raise ValueError(
                    "Operating points do not share the registered workload"
                )
            ordered = ids
            points.append(
                {
                    "arm": arm,
                    "protocol": protocol,
                    "exact": sum(r["primary"] for r in rows),
                    "screened": sum(
                        v["visible_content_screen"]
                        for v in content["by_family"].values()
                    ),
                    "capped": sum(r["capped"] for r in rows),
                    "seconds": result["seconds"],
                    "correct_per_minute": result["jobs_per_minute"],
                    "scores_sha256": digest(p),
                    "content_sha256": digest(c),
                    **({"native_batches": raw} if all_complete else {}),
                }
            )
    for p in points:
        p["dominated_by"] = [
            q["arm"] + "/" + q["protocol"]
            for q in points
            if q["seconds"] <= p["seconds"]
            and q["exact"] >= p["exact"]
            and q["screened"] >= p["screened"]
            and (
                q["seconds"] < p["seconds"]
                or q["exact"] > p["exact"]
                or q["screened"] > p["screened"]
            )
        ]
    compare(
        TRAINED,
        "development",
        "thinking",
        control=ARM,
        control_protocol="native-direct",
    )
    effect = (
        OUT
        / "comparison/development/thinking"
        / (TRAINED + "-vs-" + ARM + "-vs-native-direct.json")
    )
    save(
        OUT
        / (
            "practical-direct/all-complete.json"
            if all_complete
            else "practical-direct/frontier.json"
        ),
        {
            "points": points,
            **({"incomplete": excluded} if all_complete else {}),
            "preference_thinking_vs_strong_direct": digest(effect),
            "scope": "Descriptive finite development frontier at the original answer budgets. A dominating point takes at most as much measured service time and scores at least as highly on both complete exact delivery and the visible-content screen, with at least one strict advantage. Each point uses one fixed reader and template for all requests. The frontier is conditional on these timings and cohorts.",
        },
    )
    print(
        [
            (p["arm"], p["protocol"], p["exact"], p["screened"], p["seconds"])
            for p in points
            if not p["dominated_by"]
        ]
    )


def run():
    from scripts.generalist_campaign import commands

    folder = OUT / "practical-direct"
    invoke, grade = commands(
        Path("outputs/generalist-practical-direct"), folder / "commands.json"
    )
    grade(ARM, "native-direct")
    relations = {}
    for first, other, policy in (
        (ARM, "base", "native-direct"),
        (ARM, TRAINED, "native-direct"),
        (TRAINED, ARM, "native-direct"),
        (ARM, ARM, "thinking"),
    ):
        args = ["--control-protocol", policy] if policy != "native-direct" else []
        invoke(
            "compare",
            first,
            "development",
            "--protocol",
            "native-direct",
            "--control",
            other,
            *args,
        )
        name = first if other == "base" else first + "-vs-" + other
        if args:
            name += "-vs-" + policy
        f = OUT / "comparison/development/native-direct" / (name + ".json")
        r = read(f)
        p = r["primary"]
        if sum(x["n"] for x in p["families"].values()) != 224:
            raise ValueError("Incomplete practical comparison")
        relations[name] = {
            "sha256": digest(f),
            "materially_better": p["macro_gain"] >= 0.05
            and p["interval"][0] > 0
            and min(v["gain"] for v in p["families"].values()) >= -0.03
            and r["screen"]["interval"][0] > 0
            and r["service"]["relative_time"] <= 0.8,
            "exact_gain": p["macro_gain"],
            "interval": p["interval"],
            "time_ratio": r["service"]["relative_time"],
        }
    invoke("coqa", ARM, "--protocol", "native-direct")
    save(
        folder / "result.json",
        {"design": digest(ROOT / "strong-direct.md"), "relations": relations},
    )
    print(relations, flush=True)
    frontier()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--frontier-only",
        action="store_true",
        help="Rebuild from completed scores without performing inference.",
    )
    p.add_argument(
        "--all-complete",
        action="store_true",
        help="Audit every native direct and thinking operating point at the original per-request limits.",
    )
    args = p.parse_args()
    if args.frontier_only or args.all_complete:
        frontier(args.all_complete)
    else:
        run()
