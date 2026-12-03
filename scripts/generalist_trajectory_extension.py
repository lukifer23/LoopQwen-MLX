"""Measure the paired marginal cost and decisions of extending trajectory training."""

import argparse
from collections import defaultdict

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_seed_comparison import retained_lineages

MODES = ("full", "answer")
STEPS = (512, 2048)
FOLDER = OUT / "trajectory-campaign"
DESIGN = ROOT / "trajectory-extension.md"


def exposure():
    checkpoints = {}
    inputs = {}
    records = {}
    for mode in MODES:
        tag = "trajectory-" + mode + "-12031"
        ordered = []
        for end in range(128, 2049, 128):
            file = OUT / "trajectory-fit" / f"{tag}-{end}.json"
            r = read(file)
            if (
                r["updates"] != end
                or r["identity"]["mode"] != mode
                or len(r["records"]) != 128
            ):
                raise ValueError(file)
            inputs[str(file)] = digest(file)
            ordered.extend(r["records"])
            if end in STEPS:
                checkpoints[tag + f"-{end}"] = {
                    "step_seconds": r["seconds"],
                    "work_targets": sum(x["work_supervised"] for x in ordered),
                    "final_targets": sum(
                        x["answer_or_prose_supervised"] for x in ordered
                    ),
                    "gate": r["gate"],
                    "sequence_tokens": sum(x["sequence"] for x in ordered),
                    "initialization": r["identity"]["parent"],
                    "corpus": r["identity"]["data"],
                }
        records[mode] = ordered
        families = sorted({r["family"] for r in ordered})
        for horizon in STEPS:
            by_family = {}
            for family in families:
                selected = [r for r in ordered[:horizon] if r["family"] == family]
                times = np.array([r["seconds"] for r in selected])
                norms = np.array([r["gradient_norm"] for r in selected])
                by_family[family] = {
                    "updates": len(selected),
                    "clipped": int((norms > 1).sum()),
                    "gradient_norm_p50_p95": np.quantile(norms, [0.5, 0.95]).tolist(),
                    "optimizer_seconds": float(times.sum()),
                    "step_seconds_p50_p95": np.quantile(times, [0.5, 0.95]).tolist(),
                    "work_targets": sum(r["work_supervised"] for r in selected),
                    "final_targets": sum(
                        r["answer_or_prose_supervised"] for r in selected
                    ),
                }
            checkpoints[tag + f"-{horizon}"]["families"] = by_family
    if (
        len({v["initialization"] for v in checkpoints.values()}) != 1
        or len({v["corpus"] for v in checkpoints.values()}) != 1
    ):
        raise ValueError("Unmatched initial conditions")
    for f, a in zip(records["full"], records["answer"], strict=True):
        if (
            any(
                f[k] != a[k]
                for k in (
                    "hash",
                    "family",
                    "sequence",
                    "work_projected",
                    "answer_or_prose_supervised",
                )
            )
            or f["work_projected"] != f["work_supervised"]
            or a["work_supervised"] != 0
        ):
            raise ValueError("Nonmatched forward exposure")
    jobs = [f"trajectory-{m}-12031-2048" for m in MODES]
    extensions = {j: [] for j in jobs}
    for path in sorted((OUT / "charges").glob("*.json")):
        r = read(path)
        if r["job"] in jobs:
            if r["status"] == "running":
                raise ValueError("Extension is still running")
            inputs[str(path)] = digest(path)
            extensions[r["job"]].append(
                {
                    "status": r["status"],
                    "seconds": r["seconds"],
                    "peak_mlx": r["final"]["peak"],
                }
            )
    if any(
        not any(r["status"] == "finished" for r in rs) for rs in extensions.values()
    ):
        raise ValueError("Missing finished worker")
    result = {
        "design": digest(DESIGN),
        "checked_ordered_rows": len(records["full"]),
        "checkpoints": checkpoints,
        "extensions": extensions,
        "inputs": inputs,
    }
    save(FOLDER / "matched-2048-fit.json", result)
    return result


def macro_interval(values, groups):
    # First average questions from a common source. Then give every family the same weight.
    strata = defaultdict(list)
    for (family, _), ix in groups.items():
        strata[family].append(values[ix].mean(0))
    means = []
    draws = []
    rng = np.random.default_rng(62431)
    for family in sorted(strata):
        v = np.array(strata[family])
        n = len(v)
        means.append(v.mean(0))
        draws.append(v[rng.integers(n, size=(12000, n))].mean(1))
    center = np.mean(means, axis=0)
    interval = np.quantile(np.mean(draws, axis=0), [0.025, 0.975], axis=0)
    return [
        {"gain": float(m), "interval": q.tolist()}
        for m, q in zip(center, interval.T, strict=True)
    ]


def analyze(protocol):
    expense = exposure()
    panel = DATA / "development.json"
    cases = read(panel)
    if digest(panel) != read(ROOT / "panels.json")["splits"]["development"]["sha256"]:
        raise ValueError("Unregistered development sources")
    ids = [r["id"] for r in cases]
    _, lineages = retained_lineages(
        cases, read(OUT / "source-exposure.json")["splits"]["development"]
    )
    arms = []
    inputs = {}
    operating = {}
    by_arm = {}
    for m in MODES:
        for n in STEPS:
            name = f"trajectory-{m}-12031-{n}-q8"
            arms.append(name)
            s = OUT / "scores/development" / protocol / "batch-8" / (name + ".json")
            c = OUT / "content/development" / protocol / (name + ".json")
            scored = read(s)
            screen = {r["id"]: r["screen"] for r in read(c)["rows"]}
            rs = scored["rows"]
            if [r["id"] for r in rs] != ids or any(
                r["group"] != p["group"] for r, p in zip(rs, cases, strict=True)
            ):
                raise ValueError("Unpaired score sheet")
            inputs.update({str(s): digest(s), str(c): digest(c)})
            by_arm[name] = np.array(
                [
                    [r["primary"], screen.get(r["id"], r.get("strict_checker", False))]
                    for r in rs
                ],
                dtype=int,
            )
            operating[name] = {
                "seconds": scored["seconds"],
                "tokens": scored["tokens"],
                "capped": sum(r["capped"] for r in rs),
                "exact": int(by_arm[name][:, 0].sum()),
                "screened": int(by_arm[name][:, 1].sum()),
                "correct_per_minute": scored["jobs_per_minute"],
            }
    full = by_arm[arms[1]] - by_arm[arms[0]]
    ans = by_arm[arms[3]] - by_arm[arms[2]]
    result = {}
    families = sorted({p["family"] for p in cases})
    for col, label in enumerate(("exact", "screened")):
        vals = np.stack((full[:, col], ans[:, col], full[:, col] - ans[:, col]), axis=1)
        result[label] = {
            "by_source": dict(
                zip(
                    ("full", "answer", "difference_in_differences"),
                    macro_interval(vals, lineages),
                    strict=True,
                )
            ),
            "all_requests": {},
        }
        for j, m in enumerate(MODES):
            effect = vals[:, j]
            result[label]["all_requests"][m] = {}
            for f in ["all", *families]:
                x = effect if f == "all" else effect[[r["family"] == f for r in cases]]
                result[label]["all_requests"][m][f] = {
                    "n": len(x),
                    "rescues": int((x > 0).sum()),
                    "spoils": int((x < 0).sum()),
                }
    file = FOLDER / ("extension-" + protocol + ".json")
    save(
        file,
        {
            "design": expense["design"],
            "protocol": protocol,
            "source_groups": len(lineages),
            "workload": operating,
            "effects": result,
            "inputs": inputs,
            "fit": digest(FOLDER / "matched-2048-fit.json"),
        },
    )
    print(operating, result["exact"]["by_source"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "thinking", "thinking-long"))
    stage = p.parse_args().stage
    if stage == "fit":
        print(exposure()["checkpoints"])
    else:
        analyze(stage)
