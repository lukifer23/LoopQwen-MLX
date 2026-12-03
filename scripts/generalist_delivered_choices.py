"""Audit what completed MC replies actually endorse, including primary false negatives."""

import argparse
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_science_choices import choice

ARMS = (
    "base",
    "distilled-12031-4096-q8",
    "distilled-12031-4096-q8-once",
    "distilled-28019-4096-q8",
    "distilled-28019-4096-q8-once",
    "preference-12031-2048-q8",
    "preference-12031-2048-q8-once",
    "average-seed-3072-q8",
)


def collect():
    panel = {
        r["id"]: r for r in read(DATA / "development.json") if r["grader"] == "choice"
    }
    packet = {}
    configs = {}
    inputs = {}
    for arm in ARMS:
        policies = (
            ("thinking", "thinking-long")
            if arm in ("base", "preference-12031-2048-q8")
            else ("thinking",)
        )
        for protocol in policies:
            score = OUT / "scores/development" / protocol / "batch-8" / (arm + ".json")
            inputs[str(score)] = digest(score)
            primary = {r["id"]: r["primary"] for r in read(score)["rows"]}
            rows = {}
            for file in sorted(
                (OUT / "generation/development" / protocol / "batch-8" / arm).glob(
                    "*.json"
                )
            ):
                inputs[str(file)] = digest(file)
                for r in read(file)["rows"]:
                    i = r["id"]
                    if i not in panel:
                        continue
                    q = panel[i]
                    options = [
                        {"label": m[1], "text": m[2]}
                        for m in re.finditer(
                            r"^([A-H])[.] (.+)$", q["prompt"], re.MULTILINE
                        )
                    ]
                    if (
                        not options
                        or dict((v["label"], v["text"]) for v in options)[q["gold"][0]]
                        != q["gold"][1]
                    ):
                        raise ValueError(
                            "Choice rendering differs from the enrolled source"
                        )
                    key = None
                    picked = None
                    finished = (
                        not r["capped"] and r["closed_thought"] and bool(r["visible"])
                    )
                    if finished:
                        picked = choice(r["visible"], options)
                        if picked is None:
                            key = sha256(
                                (i + "\n" + r["visible"]).encode()
                            ).hexdigest()[:18]
                            packet[key] = {
                                "prompt": q["prompt"],
                                "visible": r["visible"],
                            }
                    if i in rows:
                        raise ValueError("Duplicate source")
                    rows[i] = {
                        "group": q["group"],
                        "family": q["family"],
                        "finished": finished,
                        "gold": q["gold"][0],
                        "literal": picked,
                        "review": key,
                        "primary": primary[i],
                    }
            if (
                set(rows) != set(panel)
                or len(rows) != 64
                or len({v["group"] for v in rows.values()}) != 64
            ):
                raise ValueError("Incomplete decision panel")
            configs[f"{protocol}/{arm}"] = rows
    return dict(sorted(packet.items())), configs, inputs


def run(stage):
    packet, configs, inputs = collect()
    if stage == "packet":
        out = Path("outputs/generalist-choice-review/packet.json")
        save(out, packet)
        print(len(packet), out)
        return
    review = read(ROOT / "delivered-choice-review.json")
    labels = review["choices"]
    if set(packet) != set(labels) or any(
        v not in ("A", "B", "C", "D", "E", "?") for v in labels.values()
    ):
        raise ValueError("Incomplete review")
    reports = {}
    for k, rows in configs.items():
        summary = Counter()
        actual = {}
        for i, r in rows.items():
            picked = labels[r["review"]] if r["review"] else r["literal"]
            yes = picked == r["gold"]
            summary.update(
                {
                    "sources": 1,
                    "finished_visible": int(r["finished"]),
                    "primary_correct": int(r["primary"]),
                    "endorsed_correct": int(yes),
                    "resolved_wrong": int(picked not in (None, "?") and not yes),
                    "review_unresolved": int(picked == "?"),
                    "gained": int(yes and not r["primary"]),
                    "lost": int(r["primary"] and not yes),
                }
            )
            actual[i] = int(yes)
        reports[k] = {"summary": summary, "endorsed_by_id": actual}
    comparisons = {}
    for key, value in reports.items():
        protocol, arm = key.split("/")
        if arm == "base":
            continue
        base = reports[protocol + "/base"]["endorsed_by_id"]
        rng = np.random.default_rng(31055)
        bs = []
        total = Counter()
        for family in ("commonsense", "science"):
            ids = sorted(i for i in base if configs[key][i]["family"] == family)
            dif = np.array([value["endorsed_by_id"][i] - base[i] for i in ids])
            total.update(dif.tolist())
            bs.append(rng.choice(dif, (12000, len(dif))).mean(axis=1))
        comparisons[key] = {
            "rescued": total[1],
            "spoiled": total[-1],
            "gain": (total[1] - total[-1]) / 64,
            "source_paired_95pct": np.quantile(
                np.mean(bs, axis=0), [0.025, 0.975]
            ).tolist(),
        }
    save(
        OUT / "delivered-choice-review.json",
        {
            "inputs": inputs,
            "review_sha256": digest(ROOT / "delivered-choice-review.json"),
            "distinct_manually_reviewed": len(packet),
            "configurations": reports,
            "versus_same_protocol_base": comparisons,
            "scope": review["scope"],
        },
    )
    print(
        {
            k: (v["summary"]["primary_correct"], v["summary"]["endorsed_correct"])
            for k, v in reports.items()
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("packet", "score"))
    run(p.parse_args().stage)
