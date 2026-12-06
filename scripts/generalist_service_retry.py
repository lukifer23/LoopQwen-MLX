"""Run and score a same-reader second attempt under the measured service budget."""

import argparse
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from loopqwen.answer_revision import proposed, select
from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_operand_campaign import LONG
from scripts.generalist_operand_results import flags, paired_sources
from scripts.generalist_service_scale_fit import PIN as TRAINING

ARMS = ("scale-compact-91009-6144-q8", "base", "scale-compact-102181-6144-q8")
DEST = OUT / "service-retry"
DESIGN = ROOT / "service-retry.md"
PIN = DESIGN.with_suffix(".json")
PUBLIC = DATA / "service-retry-public.json"
COHORT = DATA / "development.json"
FIRST = OUT / "generation/development/thinking-long/batch-8"
SECOND = DEST / "samples"
CHOICES = DEST / "choices"
LIMIT = 1320


def enroll():
    rows = read(COHORT)
    if digest(COHORT) != read(ROOT / "panels.json")["splits"]["development"]["sha256"]:
        raise ValueError("Changed development cohort")
    public = [{k: r[k] for k in ("id", "prompt", "prompt_ids")} for r in rows]
    if len({r["id"] for r in public}) != 224 or max(r["cap"] for r in rows) > 1024:
        raise ValueError("Changed prompt count or output allowance")
    save(PUBLIC, public)
    save(
        PIN,
        {
            "design": digest(DESIGN),
            "public": digest(PUBLIC),
            "cohort": digest(COHORT),
            "trained_lineages": digest(TRAINING),
            "arms": ARMS,
            "worker_seconds": LIMIT,
            "selector": digest(Path("loopqwen/answer_revision.py")),
            "sampling": {"temp": 0.7, "top_p": 0.9},
            "batch_seed": 72593,
            "cap": 1024,
            "width": 8,
            "stops": [248044, 248046],
        },
    )


def run(arm):
    import mlx.core as mx
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler

    from scripts.generalist_evaluate import load_arm
    from scripts.middle_depth_budget import worker

    pin = read(PIN)
    if (pin["design"], pin["public"], pin["selector"], pin["trained_lineages"]) != (
        digest(DESIGN),
        digest(PUBLIC),
        digest(Path("loopqwen/answer_revision.py")),
        digest(TRAINING),
    ):
        raise ValueError("Different retry study or selector")
    public = read(PUBLIC)
    width, cap = pin["width"], pin["cap"]
    with worker(
        "eval",
        "retry-" + arm,
        root=DEST,
        budgets={"eval": LIMIT},
        group_budget=("retry-" + arm, 800 if arm == "base" else 260),
    ) as guard:
        start = time.monotonic()
        model, tok, identity, bits, _ = load_arm(arm)
        tok.eos_token_ids = pin["stops"]
        labels = [tok.encode(k, add_special_tokens=False) for k in "AB"]
        if any(len(k) != 1 for k in labels):
            raise ValueError("Comparison options must use one token")
        labels = [k[0] for k in labels]
        mx.synchronize()
        loaded = time.monotonic() - start
        for i in range(0, len(public), width):
            planned = public[i : i + width]
            name = f"{i:04d}.json"
            original = FIRST / arm / name
            batch = read(original)
            keys = [r["id"] for r in planned]
            if (
                batch["identity"]["model"] != identity
                or batch["identity"]["cohort"] != pin["cohort"]
                or batch["identity"]["stops"] != pin["stops"]
                or batch["identity"]["quantization"]
                != ("bf16" if bits is None else "int8/g64")
                or [r["id"] for r in batch["rows"]] != keys
                or [len(r["prompt_ids"]) for r in planned]
                != [r["prompt_tokens"] for r in batch["rows"]]
            ):
                raise ValueError(original)
            dest = SECOND / arm / name
            source = {
                "registration": digest(PIN),
                "original_sha256": digest(original),
                "model": identity,
            }
            if not dest.exists():
                guard()
                mx.random.seed(pin["batch_seed"] + i)
                mx.synchronize()
                start = time.monotonic()
                out = batch_generate(
                    model,
                    tok,
                    [r["prompt_ids"] for r in planned],
                    sampler=make_sampler(**pin["sampling"]),
                    max_tokens=cap,
                    return_token_ids=True,
                    prefill_batch_size=4,
                    completion_batch_size=width,
                    prefill_step_size=192,
                )
                mx.synchronize()
                device = time.monotonic() - start
                rows = []
                for key, ids in zip(keys, out.token_ids, strict=True):
                    text = tok.decode(ids)
                    rows.append(
                        {
                            "id": key,
                            "ids": ids,
                            "text": text,
                            "visible": text.partition("</think>")[2].strip(),
                            "capped": len(ids) >= cap,
                        }
                    )
                save(
                    dest,
                    {
                        "identity": source,
                        "rows": rows,
                        "batch_seconds": device,
                        "load_seconds": loaded,
                        "performance": asdict(out.stats),
                        "peak_mlx_bytes": mx.get_peak_memory(),
                    },
                )
            samples = read(dest)
            if (
                samples["identity"] != source
                or [r["id"] for r in samples["rows"]] != keys
            ):
                raise ValueError(dest)
            dest_choices = CHOICES / arm / name
            provenance = {**source, "sample_sha256": digest(dest)}
            if dest_choices.exists():
                prior = read(dest_choices)
                if (
                    prior["identity"] != provenance
                    or [r["id"] for r in prior["rows"]] != keys
                ):
                    raise ValueError(dest_choices)
                continue
            choices = []
            for p, a, b in zip(planned, batch["rows"], samples["rows"], strict=True):
                guard()
                start = time.monotonic()
                first = proposed(a["visible"], a["capped"])
                after_first = time.monotonic()
                second = proposed(b["visible"], b["capped"])
                after_second = time.monotonic()
                picked = select(model, tok, p["prompt"], first, second, labels)
                mx.synchronize()
                choices.append(
                    {
                        "id": p["id"],
                        "first": first[0],
                        "second": second[0],
                        "ready": [first[1], second[1]],
                        **picked,
                        "first_delivery_seconds": after_first - start,
                        "second_delivery_seconds": after_second - after_first,
                        "selection_seconds": time.monotonic() - after_second,
                    }
                )
            save(
                dest_choices,
                {
                    "identity": provenance,
                    "rows": choices,
                    "peak_mlx_bytes": mx.get_peak_memory(),
                },
            )
            print(arm, i + width, flush=True)


def scores(arm):
    """Join the frozen, public-only choices to the existing seven-family grader."""
    from tempfile import TemporaryDirectory

    from scripts.generalist_content import content
    from scripts.generalist_score import grade_batches

    pin = read(PIN)
    if pin["cohort"] != digest(COHORT):
        raise ValueError("Changed questions or references")
    all_items = read(COHORT)
    batches = sorted((CHOICES / arm).glob("*.json"))
    if not batches or [p.name for p in batches] != [
        f"{i * 8:04d}.json" for i in range(len(batches))
    ]:
        raise ValueError("Missing or non-contiguous checked batches")
    items = all_items[: len(batches) * 8]
    source = {r["id"]: r for r in items}
    choice_rows = {}
    lengths = {}
    costs = Counter()
    trials = Counter()
    with TemporaryDirectory() as tmp:
        files = []
        for i in range(0, len(items), 8):
            name = f"{i:04d}.json"
            p, q, d = FIRST / arm / name, SECOND / arm / name, CHOICES / arm / name
            greedy, retry, selected = read(p), read(q), read(d)
            if (
                selected["identity"]["sample_sha256"] != digest(q)
                or retry["identity"]["original_sha256"] != digest(p)
                or retry["identity"]["registration"] != digest(PIN)
                or {
                    k: v
                    for k, v in selected["identity"].items()
                    if k != "sample_sha256"
                }
                != retry["identity"]
            ):
                raise ValueError(d)
            costs["first_decode"] += greedy["batch_seconds"]
            costs["retry_decode"] += retry["batch_seconds"]
            trials["greedy_tokens"] += sum(len(r["ids"]) for r in greedy["rows"])
            trials["retry_tokens"] += sum(len(r["ids"]) for r in retry["rows"])
            adjusted = []
            for g, r, c, it in zip(
                greedy["rows"],
                retry["rows"],
                selected["rows"],
                items[i : i + 8],
                strict=True,
            ):
                key = it["id"]
                if any(x["id"] != key for x in (g, r, c)):
                    raise ValueError(key)
                if [proposed(x["visible"], x["capped"])[0] for x in (g, r)] != [
                    c["first"],
                    c["second"],
                ]:
                    raise ValueError("Changed interpreter")
                for tag in (
                    "first_delivery_seconds",
                    "second_delivery_seconds",
                    "selection_seconds",
                ):
                    costs[tag] += c[tag]
                trials["greedy_capped"] += g["capped"]
                trials["retry_capped"] += r["capped"]
                trials["checked"] += c["reason"] == "checked"
                lengths[key] = len(g["ids"])
                choice_rows[key] = c
                adjusted.append(
                    {**r, "family": it["family"], "visible": c["second"]["answer"]}
                )
            path = Path(tmp) / name
            save(path, {"batch_seconds": retry["batch_seconds"], "rows": adjusted})
            files.append(path)
        _, graded = grade_batches(source, files)
    first = {k: v for k, v in flags(arm, LONG).items() if k in source}
    attempts = {}
    for r in graded:
        k = r["id"]
        c = choice_rows[k]
        screened = (
            r["strict_checker"]
            if "strict_checker" in r
            else content(source[k], c["second"]["answer"])
        )
        attempts[k] = {
            **first[k],
            "exact": bool(r["primary"]),
            "content": bool(screened),
            "finished_content": not r["capped"] and bool(screened),
        }
    retry_keys = {k for k, r in choice_rows.items() if r["retry"]}
    longest = set(sorted(source, key=lambda k: -lengths[k])[: len(retry_keys)])
    rules = {
        "always_retry": set(source),
        "completion_fallback": {
            k for k, r in choice_rows.items() if r["completion_fallback"]
        },
        "longest_first_quota": longest,
        "checked": retry_keys,
    }
    measures = ("content", "finished_content", "exact")
    checked = {k: attempts[k] if k in retry_keys else first[k] for k in source}
    policies = {}
    base = flags("base", LONG)
    if len(items) != len(all_items):
        from scripts.generalist_calculator_results import paired

        def realized(values, original, measure):
            return paired(
                {k: r[measure] for k, r in values.items()},
                {k: original[k][measure] for k in values},
            )

        for rule, selected in rules.items():
            values = {k: attempts[k] if k in selected else first[k] for k in source}
            policies[rule] = {m: realized(values, first, m) for m in measures}
        save(
            DEST / (arm + "-partial.json"),
            {
                "registration": digest(PIN),
                "arm": arm,
                "observed": len(items),
                "planned": len(all_items),
                "counts_by_family": Counter(r["family"] for r in items),
                "policies": policies,
                "trials": dict(trials),
                "observed_costs": dict(costs),
                "oracle_ceiling": {
                    m: sum(first[k][m] or attempts[k][m] for k in source)
                    for m in measures
                },
                "scope": "Observed consecutive complete batches. No registered full-panel gate is evaluated.",
            },
        )
        return
    for rule, selected in rules.items():
        values = {k: attempts[k] if k in selected else first[k] for k in source}
        policies[rule] = {
            "switches": len(selected),
            "vs_first": {m: paired_sources([(values, first)], m) for m in measures},
        }
    ceiling = {m: sum(first[k][m] or attempts[k][m] for k in source) for m in measures}
    prices = {
        "first": costs["first_decode"] + costs["first_delivery_seconds"],
        "second_only": costs["retry_decode"] + costs["second_delivery_seconds"],
        "checked": sum(costs.values()),
    }
    comparison_longest = {k: attempts[k] if k in longest else first[k] for k in source}
    checked_vs_base = paired_sources([(checked, base)], "content")
    base_seconds = read(OUT / "scores/development" / LONG / "batch-8/base.json")[
        "seconds"
    ]
    result = {
        "registration": digest(PIN),
        "arm": arm,
        "sources": len(source),
        "costs": dict(costs),
        "service_seconds": prices,
        "trials": dict(trials),
        "policies": policies,
        "oracle_ceiling": ceiling,
        "checked_vs_greedy_base": checked_vs_base,
        "checked_vs_longest_at_equal_switches": {
            m: paired_sources([(checked, comparison_longest)], m) for m in measures
        },
        "checks_on_originally_correct": sum(
            c["reason"] == "checked" and first[k]["content"]
            for k, c in choice_rows.items()
        ),
        "revision_material": policies["checked"]["vs_first"]["content"]["material"],
        "broad_quality_and_time": checked_vs_base["material"]
        and all(r["gain"] >= 0 for r in checked_vs_base["families"].values())
        and prices["checked"] <= 0.75 * base_seconds,
        "checked_without_rescue": sum(
            c["reason"] == "checked"
            and not (not first[k]["content"] and checked[k]["content"])
            for k, c in choice_rows.items()
        ),
        "rows": [
            {
                "id": k,
                "first": first[k],
                "retry": attempts[k],
                "checked_retry": k in retry_keys,
                "longest_quota_retry": k in longest,
            }
            for k in source
        ],
    }
    save(DEST / (arm + ".json"), result)
    print(
        arm,
        prices,
        {k: v["vs_first"]["content"]["candidate"] for k, v in policies.items()},
        ceiling,
        flush=True,
    )


def rebuild():
    import subprocess

    from scripts.generalist_rehearsal_rebuild import scoring_tree

    disposition = read(DEST / "disposition.json")
    arms = [a for a in ARMS if disposition["arms"][a]["selected"]]
    if not arms:
        raise ValueError("No observed selections")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    inputs = [
        Path("loopqwen"),
        Path("scripts"),
        Path("experiments"),
        Path("research/experiments"),
        ROOT,
        *(FIRST / a for a in set(arms) | {"base"}),
        *(SECOND / a for a in arms),
        *(CHOICES / a for a in arms),
    ]
    with scoring_tree(commit, inputs, [COHORT], ifeval=True) as (checkout, run_script):
        run_script("service_retry", "enroll")
        if digest(checkout / PIN) != digest(PIN):
            raise ValueError("Reconstructed public enrollment differs")
        for a in dict.fromkeys(["base", *arms]):
            run_script("calculator_results", "ordinary-long", "--arm", a)
            run_script("score", a, "development", "--protocol", LONG)
            run_script("content", a, "development", "--protocol", LONG)
        checks = {}
        for a in arms:
            run_script("service_retry", "score", a)
            suffix = "" if disposition["arms"][a]["selected"] == 224 else "-partial"
            result = DEST / (a + suffix + ".json")
            if read(checkout / result) != read(result):
                raise ValueError(result)
            checks[a] = digest(result)
    save(
        DEST / "clean-results.json",
        {
            "source_commit": commit,
            "public_cohort": digest(COHORT),
            "reconstructed_enrollment": digest(PIN),
            "regraded": checks,
        },
    )


def summarize():
    from scripts.generalist_operand_costs import worker_costs

    reports = {
        arm: read(DEST / (arm + ".json"))
        for arm in ARMS
        if (DEST / (arm + ".json")).exists()
    }
    decisions = {}
    for arm, result in reports.items():
        rows = result["rows"]
        decisions[arm] = {
            policy: {
                r["id"]: r["retry"] if r.get(selector, False) else r["first"]
                for r in rows
            }
            for policy, selector in (
                ("greedy", ""),
                ("checked", "checked_retry"),
                ("longest", "longest_quota_retry"),
            )
        }
    fitted = [a for a in ARMS if a != "base" and a in reports]
    matched = {}
    if len(fitted) == 2:
        for compared in ("greedy", "longest"):
            pairs = [(decisions[a]["checked"], decisions[a][compared]) for a in fitted]
            matched["pooled_vs_" + compared] = paired_sources(pairs, "content")
        matched["replicated_revision_gate"] = all(
            reports[a]["revision_material"] for a in fitted
        )
        matched["replicated_broad_service_gate"] = all(
            reports[a]["broad_quality_and_time"]
            and all(
                v["nll_penalty"] <= 0.10
                for v in read(OUT / "retention-effects" / (a + "-vs-base.json"))[
                    "measurements"
                ].values()
            )
            for a in fitted
        )
    if "base" in reports:
        for a in fitted:
            matched[a + "_vs_checked_base"] = paired_sources(
                [(decisions[a]["checked"], decisions["base"]["checked"])], "content"
            )
    save(
        DEST / "result.json",
        {
            "registration": digest(PIN),
            "complete": list(reports),
            "worker_costs": worker_costs(DEST),
            "matched": matched,
            "inputs": {a: digest(DEST / (a + ".json")) for a in reports},
            "scope": "Source-stratified resampling at fixed fitted orders. Both candidate training orders share the initial weights and the same 224 open questions. The checked Base comparison uses Base's own two attempts and its own verifier costs.",
        },
    )


def campaign():
    from scripts.generalist_campaign import commands
    from scripts.generalist_clearance_return import DEST as returns

    if not (returns / "disposition.json").is_file():
        raise ValueError("The preceding clearance-return evaluation is still pending")
    run_command, _ = commands(
        Path("outputs/generalist-service-retry"),
        DEST / "commands.json",
        wait_for_idle=True,
    )
    states = {}
    for arm in ARMS:
        error = None
        try:
            if len(list((CHOICES / arm).glob("*.json"))) < 28:
                run_command("service_retry", "run", arm)
        except RuntimeError as exc:
            error = str(exc)
        samples = sorted((SECOND / arm).glob("*.json"))
        choices = sorted((CHOICES / arm).glob("*.json"))
        if choices:
            scores(arm)
        states[arm] = {
            "sampled": sum(len(read(p)["rows"]) for p in samples),
            "sample_seconds_including_unchecked": sum(
                read(p)["batch_seconds"] for p in samples
            ),
            "selected": sum(len(read(p)["rows"]) for p in choices),
            "planned": 224,
            "error": error,
        }
        save(DEST / "disposition.json", {"registration": digest(PIN), "arms": states})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "phase", choices=("enroll", "run", "score", "campaign", "summary", "rebuild")
    )
    cli.add_argument("arm", choices=ARMS, nargs="?")
    args = cli.parse_args()
    if args.phase == "enroll":
        enroll()
    elif args.phase == "campaign":
        campaign()
        summarize()
    elif args.phase == "summary":
        summarize()
    elif args.phase == "rebuild":
        rebuild()
    else:
        if args.arm is None:
            cli.error("Select an enrolled reader")
        (run if args.phase == "run" else scores)(args.arm)
