"""Measure the frozen tutor's agreement with human targets at the actual supervised positions."""

import argparse
from collections import defaultdict

import numpy as np
from safetensors import safe_open

from loopqwen.io import digest, read, save
from scripts.generalist_distill import DATA, OUT, PACK, corpus, positions


def audit(until):
    rows = corpus()
    counts = defaultdict(
        lambda: {
            "positions": 0,
            "top1": 0,
            "top32": 0,
            "mass_in_top32": 0.0,
            "gold_mass_floor": 0.0,
        }
    )
    seconds = 0.0
    stored = 0
    for offset in range(0, until, PACK):
        path = DATA / "soft" / f"{offset:05}.safetensors"
        meta = read(OUT / "soft" / f"{offset:05}.json")
        if digest(path) != meta["sha256"]:
            raise ValueError(path)
        seconds += meta["seconds"]
        stored += meta["bytes"]
        with safe_open(path, framework="np") as archive:
            for j, r in enumerate(rows[offset : offset + PACK]):
                ids = archive.get_tensor(f"{j}.ids")
                mass = archive.get_tensor(f"{j}.mass")
                hard, t = positions(r)
                pos = np.array([hard[k] for k in t])
                a = np.asarray(r["a"])
                flag = ids == a[pos, None]
                has = flag.any(1)
                top = ids[np.arange(len(pos)), mass.argmax(1)] == a[pos]
                fraction = mass.sum(1)
                goldmass = np.sum(mass * flag, axis=1)
                if (
                    not np.isfinite(mass).all()
                    or np.any(fraction > 1.00002)
                    or np.any(mass < 0)
                ):
                    raise ValueError("Invalid teacher probability mass")
                special = np.isin(a[pos], [248044, 248046, 248068, 248069])
                boundary = np.flatnonzero(a == 248069)
                parts = {"all": np.ones(len(pos), dtype=bool), "control": special}
                if len(boundary):
                    parts.update(
                        reasoning=(pos < boundary[0]) & ~special,
                        visible=(pos > boundary[0]) & ~special,
                    )
                else:
                    parts["plain"] = ~special
                for part, include in parts.items():
                    stats = counts[r["family"] + "/" + part]
                    stats["positions"] += int(include.sum())
                    stats["top1"] += int(top[include].sum())
                    stats["top32"] += int(has[include].sum())
                    stats["mass_in_top32"] += float(fraction[include].sum())
                    stats["gold_mass_floor"] += float(goldmass[include].sum())
    save(
        OUT / "teacher-audit" / f"{until}.json",
        {
            "rows": until,
            "bytes": stored,
            "teacher_seconds": seconds,
            "by_family_and_target": counts,
            "definition": "Teacher forced on human-token prefixes. Report agreement at sampled positions, including the final visible body separately from controls. Absent top-32 gold receives mass zero when computing the lower bound on its probability. High agreement here does not demonstrate successful free generation.",
        },
    )
    print(
        until,
        stored,
        round(seconds, 2),
        {
            k: round(d["top1"] / d["positions"], 3)
            for k, d in counts.items()
            if k.endswith("/all")
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--until", type=int, required=True)
    audit(p.parse_args().until)
