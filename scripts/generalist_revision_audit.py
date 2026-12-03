"""Account for supervised positions and verify observed native update losses on real data."""

import argparse
import math
import random
from collections import Counter, defaultdict
from statistics import median

from loopqwen.io import digest, read, save
from scripts.generalist_distill import PACK, positions
from scripts.generalist_material import DATA, OUT, ROOT, lines
from scripts.generalist_trajectory_fit import positions_by_part


def planned(row):
    if "competing_token" in row:
        return 0, len(row["a"]), 0
    if row["boundary"] is None:
        hard, soft = positions(row)
        return 0, len(hard), len(soft)
    work, final = positions_by_part(row)
    return len(work), len(final), 0


def audit(mode, until, seed):
    dataset = DATA / "verified-revision.jsonl"
    pin = read(ROOT / "verified-revision-data.json")
    if digest(dataset) != pin["sha256"] or not 0 <= until <= 2048 or until % PACK:
        raise ValueError("Unknown cohort or checkpoint")
    rows = list(lines(dataset))
    if seed != 12031:
        for i in range(0, len(rows), PACK):
            block = rows[i : i + PACK]
            random.Random(f"trajectory/{seed}/{i}").shuffle(block)
            rows[i : i + PACK] = block
    counts = defaultdict(Counter)
    observed = defaultdict(list)
    costs = {}
    inputs = {}
    for i, row in enumerate(rows):
        group = row.get("proposal", "natural") + "/" + row["family"]
        nw, nf, soft = planned(row)
        totals = counts[group]
        totals["examples"] += 1
        totals["input_tokens"] += len(row["p"])
        totals["available_response_tokens"] += len(row["a"])
        totals["supervised_reasoning"] += nw
        totals["supervised_answer_or_prose"] += nf
        totals["teacher_distribution_targets"] += soft
        if i >= until:
            continue
        if i % PACK == 0:
            path = OUT / "revision-fit" / f"revision-{mode}-{seed}-{i + PACK}.json"
            report = read(path)
            if (
                report["identity"]["data"] != pin["sha256"]
                or report["identity"]["mode"] != mode
                or len(report["records"]) != PACK
            ):
                raise ValueError(path)
            inputs[str(path)] = digest(path)
            costs[i + PACK] = report["seconds"]
        r = report["records"][i % PACK]
        if (
            r["family"],
            r["hash"],
            r["sequence"],
            r["work_supervised"],
            r["answer_or_prose_supervised"],
        ) != (
            row["family"],
            row["prompt_hash"],
            len(row["p"]) + len(row["a"]) - 1,
            nw,
            nf,
        ):
            raise ValueError((i, r))
        if "proposal" in row:
            x = 1 - r["correct_minus_wrong_logit"]
            softplus = max(x, 0) + math.log1p(math.exp(-abs(x)))
            target = r["positive_ce"] + (0.25 if mode == "contrast" else 0.0) * softplus
            if r["proposal"] != row["proposal"] or not math.isclose(
                r["loss"], target, rel_tol=1e-5, abs_tol=1e-5
            ):
                raise ValueError(
                    "Recorded loss disagrees with the registered native objective"
                )
        observed[group].append(r)
    strata = {}
    for key, rr in observed.items():
        norms = [x["gradient_norm"] for x in rr]
        strata[key] = {
            "rows": len(rr),
            "gradient_norm_median_before_clip": median(norms),
            "clipped": sum(v > 1 for v in norms),
            "optimizer_seconds": sum(r["seconds"] for r in rr),
        }
        if "proposal" in rr[0]:
            strata[key]["median_preupdate_logit_gap"] = median(
                r["correct_minus_wrong_logit"] for r in rr
            )
    result = {
        "dataset": pin["sha256"],
        "planned_token_counts": counts,
        "actual_refit_seed": seed,
        "mode": mode,
        "updates_verified": until,
        "actual": strata,
        "fit_receipts": inputs,
        "cumulative_optimizer_seconds": costs,
        "scope": "All counts follow the actual sampled positions and training order. Gradients are global parameter norms before clipping, after combining loss terms. Gap values use the first differing canonical-answer token at the original proposed prefix.",
    }
    out = OUT / "revision-audit" / f"{mode}-{seed}-{until}.json"
    save(out, result)
    print(
        until,
        sum(v["supervised_reasoning"] for v in counts.values()),
        sum(v["supervised_answer_or_prose"] for v in counts.values()),
        sum(v["teacher_distribution_targets"] for v in counts.values()),
        costs.get(until),
    )


def paired(until, seed):
    by_mode = {}
    audits = {}
    identities = {}
    for mode in ("preserve", "contrast"):
        audit(mode, until, seed)
        name = f"{mode}-{seed}-{until}.json"
        path = OUT / "revision-audit" / name
        audits[mode] = digest(path)
        rows = []
        for offset in range(PACK, until + 1, PACK):
            receipt = read(
                OUT / "revision-fit" / f"revision-{mode}-{seed}-{offset}.json"
            )
            identity = dict(receipt["identity"])
            if (
                identity.pop("mode") != mode
                or identities.setdefault(mode, identity) != identity
            ):
                raise ValueError("Inconsistent fit identity")
            rows.extend(receipt["records"])
        by_mode[mode] = rows
    if identities["preserve"] != identities["contrast"]:
        raise ValueError(
            "Fits do not share data, runtime, parent, seed and implementation"
        )
    before = []
    counts = Counter()
    first = None
    for j, (a, b) in enumerate(zip(*by_mode.values(), strict=True), 1):
        for key in (
            "hash",
            "family",
            "sequence",
            "work_projected",
            "work_supervised",
            "answer_or_prose_supervised",
            "proposal",
        ):
            if a.get(key) != b.get(key):
                raise ValueError(f"Unmatched exposure at {j}")
        counts[a.get("proposal", "natural")] += 1
        if first is None and "proposal" in a:
            first = j
        if first is None:
            before.append(
                {
                    "step": j,
                    "loss_difference": b["loss"] - a["loss"],
                    "preclip_gradient_norm_difference": b["gradient_norm"]
                    - a["gradient_norm"],
                }
            )
    if first is None:
        raise ValueError("No proposal in measured updates")
    result = {
        "updates_per_arm": until,
        "shared_identity": identities["preserve"],
        "matched_exposures": counts,
        "verified_objective_records": audits,
        "first_penalized_update": first,
        "preintervention_native_differences": before,
        "scope": "Actual paired receipts from independently executed native fits. Initial adapter bytes, exposures, sampled projections and update horizon are matched. Values before the first proposal show ordinary backend and optimization-path variation.",
    }
    save(OUT / "revision-audit" / f"paired-{seed}-{until}.json", result)
    print("matched updates", until, "first penalized", first)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("preserve", "contrast", "paired"))
    cli.add_argument("--until", type=int, required=True)
    cli.add_argument("--seed", type=int, default=12031)
    args = cli.parse_args()
    if args.mode == "paired":
        paired(args.until, args.seed)
    else:
        audit(**vars(args))
