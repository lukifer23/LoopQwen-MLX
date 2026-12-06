"""Regenerate the source-paired whole-model and operand-supervision comparisons."""

import argparse
from collections import Counter, defaultdict

import numpy as np

from loopqwen.io import digest, read, save
from scripts.generalist_anchor_workload import workload
from scripts.generalist_calculator_results import FOLDER as EXHIBITS
from scripts.generalist_calculator_results import paired
from scripts.generalist_decision_results import effect
from scripts.generalist_delivery_fit import positions
from scripts.generalist_filing_campaign import CONTEXT
from scripts.generalist_operand_campaign import LONG, PARENT
from scripts.generalist_operand_data import (
    ARMS,
    FOLDER,
    OUT,
    PIN,
    TRAIN,
    schedule,
)
from scripts.generalist_select import evidence

NUMERIC = ("grade-school-math", "financial-reports")


def exposure(arm):
    _, mode, seed, _, _ = arm.split("-")
    rows = schedule(int(seed))
    tag = f"operand-{mode}-{seed}"
    packs = {}
    sums = Counter()
    family = defaultdict(Counter)
    durations, supported, gate_curve = [], [], {}
    for end in range(64, len(rows) + 1, 64):
        p = FOLDER / "fit" / f"{tag}-{end}.json"
        pack = read(p)
        if pack["identity"]["enrollment"] != digest(PIN):
            raise ValueError("Changed fit")
        for i, (r, step) in enumerate(
            zip(rows[end - 64 : end], pack["records"], strict=True), end - 63
        ):
            durations.append(step["seconds"])
            n = len(r.get("uses", []))
            expected = (
                i,
                r["source"],
                r["family"],
                len(positions(r)),
                len(r["compact"]) + len(r["a"]) - 1,
                n,
            )
            if expected != (
                step["step"],
                step["source"],
                step["family"],
                step["targets"],
                step["shifted"],
                step.get("choices", 0),
            ):
                raise ValueError(p)
            values = {
                "updates": 1,
                "targets": step["targets"],
                "shifted": step["shifted"],
                "operand_decisions": n,
            }
            sums.update(values)
            family[r["family"]].update(values)
            if n:
                if not np.isclose(
                    step["loss"],
                    step["ce"] + (0.25 if mode == "aligned" else 0) * step["pointer"],
                    rtol=2e-5,
                    atol=1e-6,
                ):
                    raise ValueError("Recorded combined objective differs")
                supported.append(step)
                sums.update(
                    operand_hits_before_update=round(n * step["accuracy"]),
                    operand_nll_sum_before_update=n * step["pointer"],
                )
        gate_curve[end] = pack["gate"]
        packs[str(p)] = digest(p)
    if (
        sums["targets"] != read(PIN)["targets"]
        or sums["operand_decisions"] != read(PIN)["decisions"]
    ):
        raise ValueError("Exposure differs")
    charges = [
        r
        for p in (FOLDER / "charges").glob("*.json")
        if (r := read(p))["job"] == arm.removesuffix("-q8")
    ]
    if not charges or any(r["status"] == "running" for r in charges):
        raise ValueError("Unsettled fit")
    return {
        "sums": sums,
        "families": family,
        "training": digest(TRAIN),
        "packs": packs,
        "optimizer_seconds": pack["seconds"],
        "worker_seconds": sum(r["seconds"] for r in charges),
        "peak_mlx_bytes": max(r["final"]["peak"] for r in charges if r.get("final")),
        "targets_per_optimizer_second": sums["targets"] / pack["seconds"],
        "step_seconds_median_p95": np.quantile(durations, [0.5, 0.95]).tolist(),
        "optimizer_step_seconds_sum": sum(durations),
        "first_operands": supported[0],
        "eligible_gradient_median_p95": np.quantile(
            [r["gradient_norm"] for r in supported], [0.5, 0.95]
        ).tolist(),
        "eligible_above_clip_norm": sum(r["gradient_norm"] > 1 for r in supported),
        "gate_by_update": gate_curve,
    }


def flags(arm, protocol, *, results=OUT):
    exact = read(
        results / "scores/development" / protocol / "batch-8" / (arm + ".json")
    )["rows"]
    screen = {
        r["id"]: r["screen"]
        for r in read(results / "content/development" / protocol / (arm + ".json"))[
            "rows"
        ]
    }
    if (
        len(exact) != 224
        or len({r["group"] for r in exact}) != 224
        or set(screen)
        != {r["id"] for r in exact if r["family"] != "instruction-following"}
    ):
        raise ValueError("Ordinary sources differ")
    return {
        r["id"]: {
            "family": r["family"],
            "group": r["group"],
            "exact": bool(r["primary"]),
            "content": bool(screen.get(r["id"], r.get("strict_checker", False))),
            "finished_content": bool(
                not r["capped"] and screen.get(r["id"], r.get("strict_checker", False))
            ),
        }
        for r in exact
    }


def paired_sources(pairs, measure, selected=None):
    reference = pairs[0][0]
    families = (
        sorted({r["family"] for r in reference.values()})
        if selected is None
        else list(selected)
    )
    rng = np.random.default_rng(62213)
    draw = np.zeros(20000)
    observed = 0.0
    n = 0
    result = {}
    for f in families:
        keys = sorted(k for k, r in reference.items() if r["family"] == f)
        if len(keys) != 32:
            raise ValueError(f)
        changes = []
        for a, b in pairs:
            if a.keys() != reference.keys() or b.keys() != reference.keys():
                raise ValueError("Unmatched request IDs")
            if any(
                a[k]["group"] != b[k]["group"] or a[k]["family"] != b[k]["family"]
                for k in keys
            ):
                raise ValueError("Unmatched sources")
            changes.append([int(a[k][measure]) - int(b[k][measure]) for k in keys])
        d = np.mean(changes, axis=0)
        observed += d.sum()
        n += len(keys)
        draw += rng.choice(d, (len(draw), len(d))).sum(1)
        if len(pairs) == 1:
            a, b = pairs[0]
            av = {k: a[k][measure] for k in keys}
            bv = {k: b[k][measure] for k in keys}
            result[f] = {
                "n": len(keys),
                "candidate": sum(av.values()),
                "control": sum(bv.values()),
                **paired(av, bv),
            }
    out = {
        "sources": n,
        "orders": len(pairs),
        "gain": observed / n,
        "interval": np.quantile(draw / n, [0.025, 0.975]).tolist(),
        "families": result,
    }
    if result:
        for k in (
            "candidate",
            "control",
            "rescues",
            "spoils",
            "both_wrong",
            "both_correct",
        ):
            out[k] = sum(v[k] for v in result.values())
    out["material"] = bool(out["gain"] >= 0.05 and out["interval"][0] > 0)
    return out


def native(arm, allow_partial=False):
    service = {}
    retention = read(OUT / "retention" / (arm + ".json"))
    identity = (retention["weights"], {8: "int8/g64", 16: "bf16"}[retention["bits"]])
    for split, protocol, n in (
        ("development", "thinking", 224),
        ("development", "thinking-long", 224),
        ("calculator-exhibits", "thinking", 256),
        ("calculator-tatqa", "thinking", 208),
        ("report-context", "thinking", 288),
    ):
        root = OUT / "generation" / split / protocol / "batch-8"
        b = [read(p) for p in sorted((root / arm).glob("*.json"))]
        base = [read(p) for p in sorted((root / "base").glob("*.json"))]
        native_policy = ("cohort", "protocol", "width", "stops")
        for cand, control in zip(b, base[: len(b)], strict=True):
            if (
                cand["identity"]["model"],
                cand["identity"]["quantization"],
            ) != identity:
                raise ValueError(
                    "Different release or precision on retention and generation"
                )
            if any(
                cand["identity"][k] != control["identity"][k] for k in native_policy
            ):
                raise ValueError("Mismatched public tokens or protocol")
            if [(r["id"], r["prompt_tokens"]) for r in cand["rows"]] != [
                (r["id"], r["prompt_tokens"]) for r in control["rows"]
            ]:
                raise ValueError("Unpaired generations")
        rows = [r for p in b for r in p["rows"]]
        if len(rows) > n or (len(rows) != n and not allow_partial):
            raise ValueError(root)
        if not rows:
            service[split + "/" + protocol] = {"requests": 0, "planned": n}
            continue
        service[split + "/" + protocol] = {
            "requests": len(rows),
            "planned": n,
            "capped": sum(r["capped"] for r in rows),
            "seconds": sum(p["batch_seconds"] for p in b),
            "cold_load": b[0]["load_seconds"],
            "native_batch_seconds_median_p95": np.quantile(
                [p["batch_seconds"] for p in b], [0.5, 0.95]
            ).tolist(),
            "peak_mlx_bytes": max(p["peak_mlx"] for p in b),
            **{
                k: sum(p["performance"][k] for p in b)
                for k in (
                    "prompt_tokens",
                    "generation_tokens",
                    "generation_steps",
                    "prompt_time",
                    "decode_time",
                )
            },
        }
    return service


def actions(arm):
    root = OUT / "generation/development" / LONG / "batch-8" / arm
    counts = defaultdict(Counter)
    for p in root.glob("*.json"):
        for r in read(p)["rows"]:
            counts[r["family"]][r["action"]["status"]] += 1
    return counts


def main():
    from scripts.generalist_operand_primary import report

    report()
    primary = read(FOLDER / "primary.json")
    arms, comparisons = {}, {}
    for a in ("base", PARENT, *ARMS):
        score = OUT / "scores/development/thinking-calculator/batch-8" / (a + ".json")
        context = CONTEXT / (a + ".json")
        w = workload(a)[1] if score.exists() else None
        d = {
            "workload": w,
            "long_seconds": read(
                OUT / "scores/development" / LONG / "batch-8" / (a + ".json")
            )["seconds"],
            "expanded": sum(read(context)["complete"].values())
            if context.exists()
            else None,
            "actions": actions(a),
            "execution_vs_raw": paired_sources(
                [(flags(a, LONG), flags(a, "thinking-long"))], "exact"
            ),
            "service": native(a, allow_partial=a in ARMS),
        }
        if a != "base":
            d["retention"] = evidence(a)
        if a in ARMS:
            d["training"] = exposure(a)
            tag = a.removesuffix("-q8")
            recovery = read(OUT / "verified-resume" / (tag + ".json"))
            if [v["optimizer_step"] for v in recovery["generations"]] != [1536, 1472]:
                raise ValueError(tag)
            d["storage"] = read(OUT / "storage" / (tag + ".json"))["totals"]
            p = primary["arms"][a]
            hard = a.replace("-aligned-", "-hard-")
            hard_ctx = CONTEXT / (hard + ".json")
            comparisons[a] = {
                "content_vs_base": p["content"],
                "strict_vs_base": p["strict"],
                "numeric_vs_hard": p["numeric_vs_hard"],
                "finance_vs_parent": p["contrast_vs_parent"],
                "gates": p["gates"],
                "publisher_pairs": {
                    c: {
                        k: paired(
                            read(EXHIBITS / k / (a + ".json"))["complete"],
                            read(EXHIBITS / k / (c + ".json"))["complete"],
                        )
                        for k in ("exhibits", "calculator-tatqa")
                    }
                    for c in ("base", hard, PARENT)
                },
                "expanded_vs_hard": paired(
                    read(context)["complete"], read(hard_ctx)["complete"]
                )
                if context.exists() and hard_ctx.exists()
                else None,
            }
        arms[a] = d
    result = {
        "arms": arms,
        "comparisons": comparisons,
        "numeric_across_orders": primary["numerical_pooled"],
        "whole_model_pass": primary["whole_model_pass"],
        "alignment_pass": primary["alignment_pass"],
    }

    def publishers(name):
        return {
            k: read(EXHIBITS / k / (name + ".json"))["complete"]
            for k in ("exhibits", "calculator-tatqa")
        }

    result["financial_alignment_across_orders"] = effect(
        [
            (publishers(a), publishers(a.replace("-aligned-", "-hard-")))
            for a in ARMS
            if "-aligned-" in a
        ]
    )
    save(FOLDER / "result.json", result)
    print(
        result["whole_model_pass"],
        result["alignment_pass"],
        result["numeric_across_orders"],
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--exposure", choices=ARMS)
    name = cli.parse_args().exposure
    if name:
        save(FOLDER / (name + "-exposure.json"), exposure(name))
    else:
        main()
