"""Compute product and real same-weight depth gates from complete paired source outcomes."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from loopqwen.evaluation.mechanism import unpack
from loopqwen.io import read, save, digest
from scripts.loopqwen_v2_common import MODELS, REPORT
from scripts.loopqwen_v2_grade import intervals, group_rows
from scripts.loopqwen_v2_panel import FAMILIES


def paired(scores, arms, families, which="success", variant=None):
    selected = [
        dict(r, success=r[which])
        for r in scores
        if r["family"] in families
        and (
            variant is None
            or r["family"] not in variant
            or r["variant"] == variant[r["family"]]
        )
    ]
    data = group_rows(selected, arms)
    if any(not len(data[f]) for f in families):
        raise ValueError("Incomplete diagnostic")
    return intervals({f: data[f] for f in families})


def transitions(scores, arms):
    pairs = defaultdict(dict)
    for r in scores:
        pairs[(r["family"], r["source"], r["variant"])][r["arm"]] = r

    def describe(v):
        return dict(
            success=v["success"],
            seconds=v["seconds"],
            tokens=v["tokens"],
            trace=v["trace"],
        )

    return [
        dict(
            family=f,
            source=g,
            variant=v,
            before=describe(rows[arms[0]]),
            after=describe(rows[arms[1]]),
        )
        for (f, g, v), rows in pairs.items()
        if rows[arms[0]]["success"] != rows[arms[1]]["success"]
    ]


def efficiency(split, scores):
    config = read(MODELS / "base" / "tokenizer_config.json")
    delimiters = {
        entry["content"]: int(token)
        for token, entry in config["added_tokens_decoder"].items()
        if entry["content"] in ("<think>", "</think>")
    }
    end = delimiters["</think>"]
    result = {}
    for arm in sorted({r["arm"] for r in scores}):
        costs = defaultdict(list)
        for row in scores:
            if row["arm"] != arm:
                continue
            x = unpack(
                REPORT
                / split
                / arm
                / "512"
                / (row["source"] + "-" + row["variant"] + ".json.gz")
            )
            turns = [t for o in x["outputs"] for t in o["turns"]]
            costs["job_s"].append(x["seconds"])
            costs["ttft_s"].extend(t["ttft_s"] for t in turns)
            costs["prefill_through_first_s"].extend(
                t["prefill_to_first_token_s"] for t in turns
            )
            costs["decode_s"].extend(t["decode_s"] for t in turns)
            costs["callback_s"].extend(t["seconds"] for t in x["callbacks"])
            costs["peak_bytes"].append(x["peak"])
            costs["warm_time_to_correct_s"].append(row["time_to_correct"])
            costs["generated_tokens"].append(row["tokens"])
            costs["thinking_closed"].extend(t["closed_thinking"] for t in turns)
            for turn in turns:
                # All six families use the same reasoning-enabled chat template.
                assert delimiters["<think>"] in turn["prompt_ids"][-3:]
                ids = turn["token_ids"]
                assert (end in ids) == turn["closed_thinking"]
                length = ids.index(end) if end in ids else len(ids)
                costs["thinking_span_tokens"].append(length)
                costs["post_thinking_tokens"].append(
                    len(ids) - length - int(end in ids)
                )
                costs["input_tokens"].append(len(turn["prompt_ids"]))
            costs["budget_truncation"].extend(
                o["status"] == "token_limit" for o in x["outputs"]
            )
            costs["tool_turn_limit"].extend(
                o["status"] == "turn_limit" for o in x["outputs"]
            )
            costs["deadline_miss"].append(x["seconds"] > x["deadline_s"])
            costs["cold_model_load_s"].append(x["load_s"])
        result[arm] = {
            k: dict(
                n=len(v),
                mean=float(np.mean(v)),
                sum=float(np.sum(v)),
                max=float(np.max(v)),
                p50=float(np.median(v)),
            )
            for k, v in costs.items()
            if v
        }
        result[arm]["cold_model_load_s"] = {
            "distinct_process_load_times_s": sorted(set(costs["cold_model_load_s"]))
        }
    return result


def run(split, arm, recurrence):
    arms = ["k1", "k2"] if recurrence else ["base", arm]
    out = REPORT / split / "-".join(arms)
    scores = read(out / "scores.json")
    full = paired(scores, arms, FAMILIES)
    deadline = paired(scores, arms, FAMILIES, "by_deadline")
    ordinary = paired(scores, arms, ("chat", "knowledge", "code"))
    edges = transitions(scores, arms)
    info = dict(
        arms=arms,
        split=split,
        scores=digest(out / "scores.json"),
        primary=full,
        deadline=deadline,
        ordinary=ordinary,
        changes=edges,
        efficiency=efficiency(split, scores),
    )
    if recurrence:
        weights = [
            read(REPORT / "exports" / f"{split}-{k}.json")["files"]["v2.safetensors"]
            for k in arms
        ]
        assert weights[0] == weights[1]
        diag = paired(
            scores, arms, ("tools", "documents"), variant={"documents": "edited"}
        )
        timed = paired(
            scores,
            arms,
            ("tools", "documents"),
            "by_deadline",
            variant={"documents": "edited"},
        )
        tests = dict(
            strict_gain=diag["macro"]["delta"] >= 0.05,
            positive_lower=diag["macro"]["paired95"][0] > 0,
            ordinary_preserved=ordinary["macro"]["delta"] >= -0.02,
            deadline_gain=timed["macro"]["delta"] > 0,
        )
        info.update(
            weights=weights[0], strict_diagnostic=diag, deadline_diagnostic=timed
        )
    else:
        gained = lambda f, v: sorted(
            {
                r["source"]
                for r in edges
                if r["family"] == f
                and (v is None or r["variant"] == v)
                and r["after"]["success"]
            }
        )
        # One complete job per tool source on these screens, with all required
        # own-history turns collapsed before a single source can earn a fix.
        tools = gained("tools", None)
        edits = gained("documents", "edited")
        clear = (
            ordinary["macro"]["delta"] < -0.02 and ordinary["macro"]["paired95"][1] < 0
        )
        tests = dict(
            macro_gain=full["macro"]["delta"] >= 0.08,
            tool_sources=len(tools) >= 2,
            changed_sources=len(edits) >= 2,
            preservation=not clear,
        )
        info.update(
            additional_complete_tool_sources=tools,
            additional_complete_changed_sources=edits,
        )
    info.update(
        gates={k: bool(v) for k, v in tests.items()}, passed=all(tests.values())
    )
    save(out / "decision.json", info)
    print(split, arms, tests, full["macro"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split")
    p.add_argument("--arm", default="k2")
    p.add_argument("--recurrence", action="store_true")
    a = p.parse_args()
    run(a.split, a.arm, a.recurrence)
