"""Price the untouched Base at the trained readers' native inference precision."""

import argparse
from pathlib import Path

import numpy as np

from loopqwen.generalist_calculator import deliver
from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import FOLDER as FIN
from scripts.generalist_calculator_results import paired
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_operand_campaign import LONG, delivered
from scripts.generalist_operand_results import flags, native, paired_sources
from scripts.generalist_service_scale_fit import ARMS, PARENT

DESIGN = ROOT / "service-precision.md"
PIN = DESIGN.with_suffix(".json")
DEST = OUT / "service-precision"
ARM = "base-q8"
PANELS = {
    "development": "thinking-long",
    "calculator-exhibits": "thinking",
    "calculator-tatqa": "thinking",
}


def batches(arm, split, protocol):
    return sorted(
        (OUT / "generation" / split / protocol / "batch-8" / arm).glob("*.json")
    )


def enroll():
    if any(batches(ARM, s, p) for s, p in PANELS.items()):
        raise ValueError("Register before any native generation")
    controls = {}
    for split, protocol in PANELS.items():
        controls[split] = {p.name: digest(p) for p in batches("base", split, protocol)}
        if 8 * len(controls[split]) != len(read(DATA / (split + ".json"))):
            raise ValueError("Incomplete historical Base")
    save(
        PIN,
        {
            "design": digest(DESIGN),
            "protocols": PANELS,
            "cohorts": {s: digest(DATA / (s + ".json")) for s in PANELS},
            "raw_base": controls,
            "evaluator": digest(Path("scripts/generalist_evaluate.py")),
            "control": "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
            "bits": 8,
            "group_size": 64,
            "budget": 720,
            "ordinary_budget": 460,
            "financial_budget": 260,
        },
    )


def allowance(split, protocol, width):
    pin = read(PIN)
    if (
        pin["design"] != digest(DESIGN)
        or width != 8
        or pin["protocols"][split] != protocol
        or pin["cohorts"][split] != digest(DATA / (split + ".json"))
        or pin["evaluator"] != digest(Path("scripts/generalist_evaluate.py"))
        or pin["raw_base"][split]
        != {p.name: digest(p) for p in batches("base", split, protocol)}
    ):
        raise ValueError("Changed precision comparison")
    name = "ordinary" if split == "development" else "financial"
    return DEST, {"eval": pin["budget"]}, ("precision-" + name, pin[name + "_budget"])


def practical():
    controls = {}
    for a in ("base", "instruct-q4", "strong-q4"):
        source = batches(a, "development", "native-direct")
        if len(source) != 28:
            raise ValueError("Incomplete direct comparator")
        for p in source:
            for r in read(p)["rows"]:
                if (
                    deliver(r["visible"], finished=not r["capped"])["status"]
                    != "ordinary"
                ):
                    raise ValueError("Direct control requires action regrading")
        s = read(OUT / "scores/development/native-direct/batch-8" / (a + ".json"))
        f = flags(a, "native-direct")
        controls[a] = {
            "seconds": s["seconds"],
            "exact": sum(r["exact"] for r in f.values()),
            "content": sum(r["content"] for r in f.values()),
            "finished_content": sum(r["finished_content"] for r in f.values()),
            "capped": sum(r["capped"] for r in s["rows"]),
            "raw": {str(p): digest(p) for p in source},
            "vs_long": {},
        }
        for arm in (PARENT, *ARMS):
            if (OUT / "content/development" / LONG / (arm + ".json")).exists():
                controls[a]["vs_long"][arm] = paired_sources(
                    [(flags(arm, LONG), f)], "content"
                )
    save(
        DEST / "practical.json",
        {
            "registration": digest(PIN),
            "direct": controls,
            "scope": "Each direct control used its native non-thinking template and the original shorter family-specific budget. All 224 replies per reader passed unchanged through the arithmetic interpreter. The recurring candidates used the common thinking-enabled 1,024-token comparison. These are deployment-policy comparisons.",
        },
    )


def portfolio(arm):
    grades = flags(arm, LONG)
    sources = {
        f: {k: r["content"] for k, r in grades.items() if r["family"] == f}
        for f in sorted({r["family"] for r in grades.values()})
    }
    sec = read(OUT / "scores/development" / LONG / "batch-8" / (arm + ".json"))[
        "seconds"
    ]
    for name in ("exhibits", "calculator-tatqa"):
        rec = read(FIN / name / (arm + ".json"))
        sources[name] = rec["complete"]
        sec += rec["service_plus_delivery_seconds"]
    if sum(map(len, sources.values())) != 340:
        raise ValueError("Incomplete 340-job comparison")
    return sources, sec


def contrast(arm, ctrl):
    source, sec = portfolio(arm)
    other, base_sec = portfolio(ctrl)
    rng = np.random.default_rng(73129)
    draw = np.zeros(20000)
    better = worse = success = 0
    publishers = {}
    for f in sorted(source):
        if source[f].keys() != other[f].keys():
            raise ValueError(f)
        d = np.array([int(source[f][k]) - int(other[f][k]) for k in sorted(source[f])])
        draw += rng.choice(d, size=(len(draw), len(d))).sum(1)
        better += int((d > 0).sum())
        worse += int((d < 0).sum())
        success += sum(source[f].values())
        if f in ("exhibits", "calculator-tatqa"):
            publishers[f] = paired(source[f], other[f])
    interval = np.quantile(draw / 340, [0.025, 0.975]).tolist()
    a, b = flags(arm, LONG), flags(ctrl, LONG)
    ordinary = {
        m: paired_sources([(a, b)], m) for m in ("content", "finished_content", "exact")
    }
    return {
        "success": success,
        "control": success - better + worse,
        "rescues": better,
        "spoils": worse,
        "gain": (better - worse) / 340,
        "interval": interval,
        "seconds": sec,
        "control_seconds": base_sec,
        "systems_gate": interval[0] > -0.03 and sec <= 0.75 * base_sec,
        "ordinary": ordinary,
        "publishers": publishers,
    }


def results():
    from scripts.generalist_operand_costs import worker_costs

    native_rows = native(ARM, allow_partial=True)
    keys = [f"{split}/{protocol}" for split, protocol in PANELS.items()]
    matched = {key: native_rows[key] for key in keys}
    complete = all(r["requests"] == r["planned"] for r in matched.values())
    result = {
        "registration": digest(PIN),
        "native": matched,
        "costs": worker_costs(DEST),
        "complete": complete,
    }
    if complete:
        result["precision_only"] = contrast(ARM, "base")
        result["same_precision"] = {arm: contrast(arm, ARM) for arm in (PARENT, *ARMS)}
    save(DEST / "result.json", result)
    print(
        complete,
        {
            k: (r["success"], r["control"], r["systems_gate"])
            for k, r in result.get("same_precision", {}).items()
        },
        flush=True,
    )


def campaign():
    from scripts.generalist_campaign import commands

    run, _ = commands(
        Path("outputs/generalist-service-precision"),
        DEST / "commands.json",
        wait_for_idle=True,
    )
    states = {}
    for split, protocol in PANELS.items():
        try:
            run("evaluate", ARM, split, "--protocol", protocol)
            if split == "development":
                for scorer in ("score", "content"):
                    run(scorer, ARM, split, "--protocol", protocol)
                delivered(ARM, run)
            else:
                run(
                    "calculator_results",
                    "exhibits" if split == "calculator-exhibits" else "transfer",
                    "--arm",
                    ARM,
                )
            states[split] = "finished"
        except RuntimeError as exc:
            states[split] = str(exc)
        save(DEST / "disposition.json", {"registration": digest(PIN), "panels": states})
    practical()
    results()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("enroll", "practical", "results", "campaign"))
    opts = cli.parse_args()
    {
        "enroll": enroll,
        "practical": practical,
        "results": results,
        "campaign": campaign,
    }[opts.command]()
