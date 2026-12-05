"""Score parent-guided decision preservation with paired source-level uncertainty."""

import math
from collections import Counter
from pathlib import Path

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_anchor_workload import workload
from scripts.generalist_audio_work_order import FOLDER as AUDIO
from scripts.generalist_calculator_results import FOLDER as EXHIBITS
from scripts.generalist_calculator_results import paired
from scripts.generalist_decision_teacher import (
    ARMS,
    FOLDER,
    PIN,
    SEEDS,
    TEACHER,
    checked,
    key,
    schedule,
)
from scripts.generalist_delivery_fit import positions
from scripts.generalist_filing_campaign import CONTEXT
from scripts.generalist_material import DATA, OUT
from scripts.generalist_select import evidence

STRATA = ("exhibits", "calculator-tatqa")
HARD = tuple(f"nonfiction-mixed-{seed}-512-q8" for seed in SEEDS)


def effect(pairs):
    """Average fitting orders within a source, preserving the two publisher sizes."""
    rng = np.random.default_rng(42019)
    draws = np.zeros(20000)
    observed = 0.0
    for family, n in zip(STRATA, (64, 52), strict=True):
        differences = []
        for candidate, control in pairs:
            a, b = candidate[family], control[family]
            if (
                a.keys() != b.keys()
                or len(a) != n
                or a.keys() != pairs[0][0][family].keys()
            ):
                raise ValueError("Unpaired publisher sources")
            differences.append([int(a[k]) - int(b[k]) for k in sorted(a)])
        d = np.mean(differences, axis=0)
        draws += rng.choice(d, (len(draws), n)).sum(axis=1)
        observed += d.sum()
    interval = np.quantile(draws / 116, [0.025, 0.975]).tolist()
    return {
        "sources": 116,
        "orders": len(pairs),
        "gain": observed / 116,
        "interval": interval,
        "passed": bool(observed / 116 >= 0.05 and interval[0] > 0),
    }


def training(seed):
    ref = {}
    cache = read(FOLDER / "teacher.json")
    for name, sha in cache["packs"].items():
        if digest(Path(name)) != sha:
            raise ValueError(name)
        for r in read(name)["rows"]:
            if r["key"] in ref:
                raise ValueError("Duplicate parent answer")
            ref[r["key"]] = r
    if len(ref) != 192:
        raise ValueError("Incomplete teacher")
    counts, norms, packs = Counter(), {}, {}
    rows = read(schedule(seed))
    for end in range(64, 513, 64):
        p = FOLDER / "fit" / f"preserved-{seed}-{end}.json"
        pack = read(p)
        if pack["identity"]["enrollment"] != digest(PIN) or pack["identity"][
            "teacher"
        ] != digest(FOLDER / "teacher.json"):
            raise ValueError(p)
        for i, (r, record) in enumerate(
            zip(rows[end - 64 : end], pack["records"], strict=True), end - 63
        ):
            t = ref.get(key(r))
            accepted = t is not None and t["accepted"]
            expected = (
                i,
                r["family"],
                r["source"],
                len(positions(r)),
                len(r["compact"]) + len(r["a"]) - 1,
                len(t["positions"]) if accepted else 0,
                len(r["compact"]) + len(t["tokens"]) - 1 if accepted else 0,
            )
            fields = (
                "step",
                "family",
                "source",
                "targets",
                "shifted",
                "soft_targets",
                "extra_shifted",
            )
            if tuple(record[k] for k in fields) != expected:
                raise ValueError((p, i))
            counts.update({k: record[k] for k in fields[3:]})
            if "gradient_norms" in record:
                norms.setdefault(r["family"], record["gradient_norms"])
        packs[str(p)] = digest(p)
    return {
        "training": digest(schedule(seed)),
        "packs": packs,
        "updates": len(rows),
        "tokens": counts,
        "first_gradient_norms": norms,
        "optimizer_seconds": pack["seconds"],
    }


def expanded_effect(jobs):
    """Pair the focal change with the identical FinQA source under compact evidence."""
    deltas, interactions = [], []
    for arm, hard in zip(ARMS, HARD, strict=True):
        expanded = [
            read(CONTEXT / (name + ".json"))["complete"] for name in (arm, hard)
        ]
        compact = [jobs[name]["exhibits"] for name in (arm, hard)]
        ids = sorted(expanded[0])
        if len(ids) != 64 or any(sorted(r) != ids for r in expanded + compact):
            raise ValueError("Changed full-filing intervention sources")

        def difference(x, ordered):
            return np.array([int(x[0][k]) - int(x[1][k]) for k in ordered])

        d = difference(expanded, ids)
        deltas.append(d)
        interactions.append(d - difference(compact, ids))
    result = {}
    for name, values in (
        ("expanded", deltas),
        ("expanded_minus_compact", interactions),
    ):
        d = np.mean(values, axis=0)
        draws = np.random.default_rng(42019).choice(d, (20000, len(d))).mean(axis=1)
        result[name] = {
            "sources": len(d),
            "orders": len(values),
            "gain": float(d.mean()),
            "interval": np.quantile(draws, [0.025, 0.975]).tolist(),
        }
    return result


def parent_partition(jobs, arm, hard):
    """Locate every changed source by whether the frozen teacher solved it."""
    result = {}
    for family in jobs[arm]:
        groups = {
            k: []
            for k in (
                "restored_parent",
                "surpassed_parent",
                "lost_parent",
                "lost_control_gain",
            )
        }
        for source, old in jobs[hard][family].items():
            new = jobs[arm][family][source]
            if old == new:
                continue
            parent = jobs[TEACHER][family][source]
            if new:
                group = "restored_parent" if parent else "surpassed_parent"
            else:
                group = "lost_parent" if parent else "lost_control_gain"
            groups[group].append(source)
        result[family] = groups
    return result


def examples(arm, hard):
    selected = {}
    for corpus, label in zip(STRATA, ("company", "sampling_unit"), strict=True):
        a, b = (read(EXHIBITS / corpus / (name + ".json")) for name in (arm, hard))
        previous = {r["id"]: r for r in b["rows"]}
        ordered = sorted(a["rows"], key=lambda r: r["id"])
        for direction in (True, False):
            differing = [
                r
                for r in ordered
                if r["correct"] == direction
                and previous[r["id"]]["correct"] != direction
            ]
            if not differing:
                continue
            source = next(
                (
                    r[label]
                    for r in differing
                    if a["complete"][r[label]] != b["complete"][r[label]]
                ),
                differing[0][label],
            )
            rows = [r for r in ordered if r[label] == source]
            if len(rows) != 4:
                raise ValueError("Incomplete source example")
            selected[corpus + ("/rescue" if direction else "/spoil")] = {
                "source": source,
                "complete": [b["complete"][source], a["complete"][source]],
                "forks": [
                    {
                        "id": r["id"],
                        "reference": r["gold"],
                        "hard": previous[r["id"]]["delivery"]["answer"],
                        "guided": r["delivery"]["answer"],
                    }
                    for r in rows
                ],
            }
    return selected


def report():
    checked()
    jobs, arms = {}, {}
    for arm in dict.fromkeys(("base", TEACHER, *HARD, *ARMS)):
        jobs[arm], cost = workload(arm)
        context = read(CONTEXT / (arm + ".json"))
        arms[arm] = {
            "workload": cost,
            "expanded": sum(context["complete"].values()),
            "expanded_seconds": context["cost"],
        }
    comparisons = {}
    service = {}
    for seed, arm, hard in zip(SEEDS, ARMS, HARD, strict=True):
        tag = arm.removesuffix("-q8")
        entry = arms[arm]
        entry["training"] = training(seed)
        fidelity = {}
        for name in (hard, arm):
            assay = FOLDER / "fidelity" / (name + ".json")
            data = read(assay)
            fidelity[name] = {
                "summary": data["families"]["all"],
                "complete_training_sources": sum(data["complete"].values()),
                "receipt": digest(assay),
            }
        entry["training_fidelity"] = fidelity
        entry["retention"] = evidence(arm)
        entry["storage"] = read(OUT / "storage" / (tag + ".json"))["totals"]
        recovery = read(OUT / "verified-resume" / (tag + ".json"))
        if [r["optimizer_step"] for r in recovery["generations"]] != [512, 448]:
            raise ValueError("Unexpected recovery horizon")
        audio = read(AUDIO / (arm + ".json"))
        entry["audio"] = {
            "correct": sum(r["correct"] for r in audio["replies"]),
            "complete": audio["complete"],
            "responses": [r["reply"]["answer"] for r in audio["replies"]],
            "transcript": digest(AUDIO / (arm + ".json")),
        }
        decisions = effect([(jobs[arm], jobs[hard])])
        views = {}
        for control in ("base", hard, TEACHER):
            results = {s: paired(jobs[arm][s], jobs[control][s]) for s in jobs[arm]}
            results["expanded"] = paired(
                read(CONTEXT / (arm + ".json"))["complete"],
                read(CONTEXT / (control + ".json"))["complete"],
            )
            views[control] = results
        long = read(OUT / "comparison/development/thinking-long" / (arm + ".json"))
        content = long["screen"]
        gates = {
            "actions": decisions["passed"],
            "retain": entry["retention"]["prose_ok"],
            "content": content["macro_gain"] >= 0.05 and content["interval"][0] > 0,
        }
        comparisons[arm] = {
            "matched_primary": decisions,
            "parent_partition": parent_partition(jobs, arm, hard),
            "examples": examples(arm, hard),
            "paired": views,
            "long": long,
            "gates": gates,
        }
        service[arm] = {}
        for split, protocol, n in (
            ("development", "thinking", 224),
            ("development", "thinking-long", 224),
            ("calculator-exhibits", "thinking", 256),
            ("calculator-tatqa", "thinking", 208),
            ("report-context", "thinking", 288),
        ):
            root = OUT / "generation" / split / protocol / "batch-8"

            corpus = DATA / (split + ".json")
            expected = [(r["id"], len(r["prompt_ids"])) for r in read(corpus)]
            if len(expected) != n or len({i for i, _ in expected}) != n:
                raise ValueError(corpus)
            frozen = {
                "cohort": digest(corpus),
                "protocol": protocol,
                "width": 8,
                "stops": [248044, 248046],
            }
            costs = {}
            for name in ("base", hard, arm):
                batches = [read(p) for p in sorted((root / name).glob("*.json"))]
                for batch in batches:
                    if any(batch["identity"][k] != v for k, v in frozen.items()):
                        raise ValueError(
                            "Different pretokenized corpus or decoding policy"
                        )
                actual = [r for batch in batches for r in batch["rows"]]
                if [(r["id"], r["prompt_tokens"]) for r in actual] != expected:
                    raise ValueError("Different service enrollment or prompt length")
                costs[name] = {
                    "prompt_tokens": sum(
                        b["performance"]["prompt_tokens"] for b in batches
                    ),
                    "generation_tokens": sum(
                        b["performance"]["generation_tokens"] for b in batches
                    ),
                    "generation_steps": sum(
                        b["performance"]["generation_steps"] for b in batches
                    ),
                    "prefill_seconds": sum(
                        b["performance"]["prompt_time"] for b in batches
                    ),
                    "decode_seconds": sum(
                        b["performance"]["decode_time"] for b in batches
                    ),
                    "first_batch_load_seconds": batches[0]["load_seconds"],
                    "native_service_seconds": sum(b["batch_seconds"] for b in batches),
                    "peak_mlx_bytes": max(b["peak_mlx"] for b in batches),
                    "capped": sum(r["capped"] for r in actual),
                }
            service[arm][split + "/" + protocol] = {
                "requests": n,
                "capped": sum(r["capped"] for r in actual),
                "cohort": frozen["cohort"],
                "costs": costs,
            }
    charges = [read(p) for p in sorted((FOLDER / "charges").glob("*.json"))]
    if any(r["status"] == "running" for r in charges):
        raise ValueError("Unsettled charges")
    fit = sum(r["seconds"] for r in charges if r["stage"] == "fit")
    evaluation = sum(r["seconds"] for r in charges if r["stage"] == "eval")

    def fitting_charge(job):
        return sum(
            r["seconds"] for r in charges if r["job"] == job and r["stage"] == "fit"
        )

    teacher_seconds = fitting_charge("decision-distillation-teacher")
    for seed, arm, hard in zip(SEEDS, ARMS, HARD, strict=True):
        fit_seconds = fitting_charge(arm.removesuffix("-q8"))
        control_exposure = OUT / "technical-rehearsal" / f"mixed-{seed}-exposure.json"
        control_seconds = read(control_exposure)["worker_seconds"]
        extra = teacher_seconds + fit_seconds - control_seconds
        gain = (
            arms[hard]["workload"]["total_seconds"]
            - arms[arm]["workload"]["total_seconds"]
        )
        arms[arm]["cost_vs_hard"] = {
            "teacher_seconds": teacher_seconds,
            "guided_fit_seconds": fit_seconds,
            "control_fit_seconds": control_seconds,
            "extra_single_fit_seconds": extra,
            "portfolio_seconds_saved": gain,
            "portfolios_repaying_worker_time": math.ceil(extra / gain)
            if gain > 0
            else None,
            "scope": "Each single deployment pays the entire teacher once. The observed 340-job mix has 688 queries. The time calculation makes no quality-equivalence claim.",
        }
    result = {
        "arms": arms,
        "comparisons": comparisons,
        "service": service,
        "worker_seconds": {"fit": fit, "eval": evaluation},
        "secondary_full_filing": expanded_effect(jobs),
        "across_orders": effect(
            [(jobs[a], jobs[h]) for a, h in zip(ARMS, HARD, strict=True)]
        ),
        "passed": all(all(c["gates"].values()) for c in comparisons.values()),
        "teacher": digest(FOLDER / "teacher.json"),
    }
    save(FOLDER / "result.json", result)
    return result


if __name__ == "__main__":
    result = report()
    print(result["passed"], result["across_orders"], result["worker_seconds"])
