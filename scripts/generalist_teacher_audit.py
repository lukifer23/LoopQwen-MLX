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


def mixture(until):
    """Analyze the independent-position optimum of the coarse teacher and hard loss."""
    rows = corpus()
    if until <= 0 or until > len(rows) or until % PACK:
        raise ValueError("Expected whole archived teacher packs")
    result = {}
    sources = {}
    for offset in range(0, until, PACK):
        path = DATA / "soft" / f"{offset:05}.safetensors"
        sha = digest(path)
        if sha != read(OUT / "soft" / f"{offset:05}.json")["sha256"]:
            raise ValueError(path)
        sources[path.name] = sha
        with safe_open(path, framework="np") as tensors:
            for j, r in enumerate(rows[offset : offset + PACK]):
                hard, soft = positions(r)
                labels = np.asarray(r["a"])[np.asarray(hard)[soft]]
                ids = tensors.get_tensor(f"{j}.ids")
                mass = tensors.get_tensor(f"{j}.mass").astype(np.float64)
                remaining = np.maximum(0, 1 - mass.sum(axis=1))
                hit = ids == labels[:, None]
                target = hit.any(axis=1)
                # If gold is outside the retained top 32, its hard term assigns the entire
                # outside bucket to gold at the unrestricted individual-position optimum.
                gold_mass = np.where(target, (mass * hit).sum(axis=1), remaining)
                other = np.where(hit, 0, mass).max(axis=1)
                alpha = (
                    (1.2 if r["teacher"] == "base" else 0.35) * len(hard) / len(soft)
                )
                mixed = (1 + alpha * gold_mass) / (1 + alpha)
                max_individual = alpha * other / (1 + alpha)
                max_outside = np.where(target, alpha * remaining / (1 + alpha), 0)
                group = result.setdefault(
                    r["family"],
                    {
                        "teacher": r["teacher"],
                        "positions": 0,
                        "teacher_disagreed": 0,
                        "annotated_token_strict_mode": 0,
                        "competitor_strictly_higher": 0,
                        "unresolved": 0,
                        "min_annotated_probability": 1.0,
                        "max_relative_teacher_weight": 0.0,
                    },
                )
                group["positions"] += len(soft)
                group["teacher_disagreed"] += int(
                    (ids[np.arange(len(labels)), mass.argmax(axis=1)] != labels).sum()
                )
                wins = int((mixed > np.maximum(max_individual, max_outside)).sum())
                losses = int((mixed < max_individual).sum())
                group["annotated_token_strict_mode"] += wins
                group["competitor_strictly_higher"] += losses
                group["unresolved"] += len(soft) - wins - losses
                group["min_annotated_probability"] = min(
                    group["min_annotated_probability"], float(mixed.min())
                )
                group["max_relative_teacher_weight"] = max(
                    group["max_relative_teacher_weight"], alpha
                )
    save(
        OUT / "teacher-audit" / f"mixed-objective-{until}.json",
        {
            "examples": until,
            "teacher_packs": sources,
            "families": result,
            "scope": "Ideal distribution for one unconstrained soft-supervised position under the per-example mean hard cross entropy and mean top-32 plus residual bucket KL. Ignores finite-logit numerical clamps. When gold is inside the top 32, compare against the whole residual mass as a conservative upper bound on any unseen competitor. Actual shared weights, optimization, and free generation couple the positions.",
        },
    )
    for f, g in result.items():
        print(
            f,
            g["positions"],
            g["teacher_disagreed"],
            g["annotated_token_strict_mode"],
            g["competitor_strictly_higher"],
            g["unresolved"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--until", type=int, required=True)
    p.add_argument("--mixture", action="store_true")
    args = p.parse_args()
    (mixture if args.mixture else audit)(args.until)
