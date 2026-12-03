"""Measure the four-billion-parameter practical reader with its direct template."""

import argparse
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_material import OUT, ROOT

ARM = "strong-q4"
TRAINED = "preference-12031-2048-q8"


def frontier():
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
    for protocol, arms in (("thinking", original), ("native-direct", common)):
        for arm in arms:
            p = OUT / "scores/development" / protocol / "batch-8" / (arm + ".json")
            c = OUT / "content/development" / protocol / (arm + ".json")
            result, content = read(p), read(c)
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
        OUT / "practical-direct/frontier.json",
        {
            "points": points,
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
    if p.parse_args().frontier_only:
        frontier()
    else:
        run()
