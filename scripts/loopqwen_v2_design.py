"""Prospective paired source-cluster power and cost calculations from the disjoint pilot."""

import hashlib

import numpy as np

from loopqwen.io import digest, read, save
from scripts.loopqwen_v2_common import REPORT, SPEC
from scripts.loopqwen_v2_grade import group_rows
from scripts.loopqwen_v2_panel import FAMILIES, ROOT
from scripts.middle_depth_budget import ROOT as V1

NATIVE = REPORT / "pilot/base-initial/scores.json"


def probabilities(base, loop, d):
    d = min(max(d, abs(loop - base)), min(loop + base, 2 - loop - base))
    gain = (d + loop - base) / 2
    loss = (d - loop + base) / 2
    return np.maximum([1 - base - gain, loss, gain, base - loss], 0)


def simulated(sizes, probs, public, rng):
    # A four-category multinomial resamples whole source outcomes. This is the
    # source percentile bootstrap when variants within a source agree perfectly.
    passed = []
    breadth = []
    for rep in range(200):
        counts = [rng.multinomial(n, p) for n, p in zip(sizes, probs, strict=True)]
        boot = [
            rng.multinomial(n, c / n, size=10000) / n for n, c in zip(sizes, counts)
        ]
        m = np.mean(boot, axis=0)
        d = m[:, 2] - m[:, 1]
        if public:
            passed.append(np.quantile(d, 0.025) > -0.02)
        else:
            c = np.array([v / n for v, n in zip(counts, sizes)])
            b = c[:, 1] + c[:, 3]
            l = c[:, 2] + c[:, 3]
            fam = (l - b >= 0.05) & (l >= 1.15 * b) & (b > 0)
            joint = (
                len(fam[fam]) >= 4
                and fam[2]
                and fam[3]
                and (fam[1] or fam[4])
                and np.all(l - b >= -0.02)
                and l[3] >= 0.5
            )
            ok = (
                l.mean() - b.mean() >= 0.1
                and l.mean() >= 0.6
                and np.quantile(d / (m[:, 1] + m[:, 3]), 0.025) >= 0.15
            )
            passed.append(ok)
            breadth.append(ok and joint)
    return dict(
        n=sizes,
        interval_gate_probability=float(np.mean(passed)),
        full_point_and_interval_probability=float(np.mean(breadth))
        if breadth
        else None,
        simulations=200,
    )


def run():
    rng = np.random.default_rng(81027)
    scores = read(NATIVE)
    by = group_rows(scores, ["base", "initial"])
    discord = {f: float(np.mean(np.abs(x[:, 1] - x[:, 0]))) for f, x in by.items()}
    probs = [probabilities(0.48, 0.65, discord[f]) for f in FAMILIES]
    results = [simulated([n] * 6, probs, False, rng) for n in (80, 100, 120)]
    hist = read(V1 / "standard-five/result.json")["benchmarks"]
    enrollment = read(V1 / "standard-five/enrollment.json")["tasks"]
    tasks = list(hist)
    rates = [(hist[t]["gains"] + hist[t]["losses"]) / 50 for t in tasks]
    public = []
    for total in (1500, 2000, 2500, 3000):
        sizes = [0] * 5
        for j in range(total):
            # Keep all enrolled historical items out of the new public cohort.
            t = min(
                (i for i in range(5) if sizes[i] < enrollment[tasks[i]]["size"] - 50),
                key=lambda i: sizes[i],
            )
            sizes[t] += 1
        public.append(
            simulated(sizes, [probabilities(0.5, 0.5, d) for d in rates], True, rng)
        )
    primary = next(
        (r["n"][0] for r in results if r["interval_gate_probability"] >= 0.8), None
    )
    pub = next((r["n"] for r in public if r["interval_gate_probability"] >= 0.8), None)
    byfam = {
        f: sum(s["seconds"] for s in scores if s["family"] == f) / len(by[f])
        for f in FAMILIES
    }
    pubcost = sum(
        (hist[t]["base"]["seconds"] + hist[t]["loop"]["seconds"]) / 50 * n
        for t, n in zip(tasks, pub or public[-1]["n"])
    )
    est = 2 * (sum(byfam.values()) * (primary or 120) * (1 + 0.25 * 2) + pubcost)
    indices = {}
    for t, n in zip(tasks, pub or []):
        excluded = set(enrollment[t]["indices"])
        indices[t] = sorted(
            (i for i in range(enrollment[t]["size"]) if i not in excluded),
            key=lambda i: hashlib.sha256(f"v2-public-81027/{t}/{i}".encode()).digest(),
        )[:n]
    save(
        ROOT / "public-enrollment.json",
        dict(
            indices=indices,
            upstream={
                t: {k: enrollment[t][k] for k in ("harness_yaml", "sha", "split")}
                for t in tasks
            },
        ),
    )
    save(
        REPORT / "design.json",
        dict(
            planning_complete=True,
            registration=digest(SPEC),
            pilot=digest(NATIVE),
            pilot_groups=18,
            source_mean_absolute_paired_discordance=discord,
            seconds_per_source_pair=byfam,
            design_assumption="One binary paired outcome per independent source. Perfect within-source variant dependence. Pilot discordance clipped to feasible marginal bounds. Public planning uses archived v1 discordance.",
            design_marginals=[0.48, 0.65],
            public_marginal_delta=0,
            primary=results,
            public=public,
            locked_groups_per_family=primary,
            locked_public_sizes=dict(zip(tasks, pub or [])),
            public_enrollment=digest(ROOT / "public-enrollment.json"),
            projected_confirmation_seconds=est,
            projection="Two cohorts, both arms, pilot variants and follow-ups, 25% repeated with double generation cost; includes public for both seeds. Secondary cross-checks and process overhead draw on remaining credit.",
            affordable_at_pilot_rate=est <= 28800,
            screen_independent=True,
            seed=81027,
            bootstrap=10000,
            locked_dev=digest(ROOT / "dev.json"),
            grader=digest(__import__("pathlib").Path("scripts/loopqwen_v2_grade.py")),
        ),
    )


if __name__ == "__main__":
    run()
