"""Adjudicate source-grounded intermediate supervision against both matched fits."""

import argparse
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_campaign import commands
from scripts.generalist_fit import RELEASE
from scripts.generalist_grounded_work import DESIGN, FOLDER
from scripts.generalist_material import OUT
from scripts.generalist_qualification import confirmations
from scripts.generalist_select import evidence

PROTOCOLS = ("thinking", "thinking-long")


def controls(horizon):
    return [f"trajectory-{mode}-12031-{horizon}-q8" for mode in ("full", "answer")]


def matched_horizon():
    for horizon in (2048, 512):
        for protocol in PROTOCOLS:
            a, b = controls(horizon)
            path = OUT / "comparison/development" / protocol / f"{a}-vs-{b}.json"
            if not path.is_file():
                break
            record = read(path)
            if (a, b) != (record["candidate"], record["control"]) or sum(
                r["n"] for r in record["primary"]["families"].values()
            ) != 224:
                raise ValueError(f"Incomplete matched control panels at {path}")
        else:
            return horizon
    raise ValueError("Neither matched horizon has completed both allowances")


def contrast(arm, other, protocol):
    name = arm if other == "base" else f"{arm}-vs-{other}"
    path = OUT / "comparison/development" / protocol / (name + ".json")
    c = read(path)
    if (arm, other) != (c["candidate"], c["control"]) or sum(
        f["n"] for f in c["primary"]["families"].values()
    ) != 224:
        raise ValueError(path)
    return c


def selection(arm, peers):
    first = evidence(arm)
    if "missing" in first:
        raise ValueError(first)
    registered = {}
    for protocol in PROTOCOLS:
        base = contrast(arm, "base", protocol)
        differences = {p: contrast(arm, p, protocol) for p in peers}
        # In an aggregate exact tie the faster sibling is the practical reference.
        best = max(
            peers,
            key=lambda p: (
                sum(f["base"] for f in differences[p]["primary"]["families"].values()),
                -differences[p]["service"]["base_seconds"],
            ),
        )
        vs_base = (
            base["primary"]["quality_threshold"]
            and base["screen"]["quality_threshold"]
            and base["service"]["speed_threshold"]
        )
        matched = all(
            v["primary"]["macro_gain"] >= 0.05 and v["primary"]["interval"][0] > 0
            for v in differences.values()
        )
        domain = min(
            f["gain"] for f in differences[best]["primary"]["families"].values()
        )
        registered[protocol] = {
            "base_quality_and_service": vs_base,
            "matched_gain_and_interval": matched,
            "domain_comparator": best,
            "minimum_domain_gain": domain,
            "comparisons": {
                p: {key: v["primary"][key] for key in ("macro_gain", "interval")}
                for p, v in differences.items()
            },
            "passed": vs_base and matched and domain >= -0.03,
        }
    return {
        "arm": arm,
        "design": digest(DESIGN),
        "retention_and_original": first,
        "protocols": registered,
        "passed": first["development_pass"]
        and all(r["passed"] for r in registered.values()),
    }


def campaign():
    horizon = matched_horizon()
    run, grade = commands(Path("outputs/generalist-grounded"), FOLDER / "commands.json")

    def measure(seed):
        tag = f"grounded-{seed}-{horizon}"
        release = RELEASE / (tag + ".safetensors")
        if not release.is_file():
            run("grounded_work", "fit", "--seed", seed, "--until", horizon)
        meta = read(release.with_suffix(".json"))
        if meta["sha256"] != digest(release) or meta["identity"]["design"] != digest(
            DESIGN
        ):
            raise ValueError(f"Different release for {tag}")
        run("recovery", tag)
        arm = tag + "-q8"
        for protocol in PROTOCOLS:
            grade(arm, protocol)
            for other in [
                "base",
                f"preference-{seed}-2048-q8",
                *(controls(horizon) if seed == 12031 else []),
            ]:
                run(
                    "compare",
                    arm,
                    "development",
                    "--protocol",
                    protocol,
                    "--control",
                    other,
                )
            run("coqa", arm, "--protocol", protocol)
        run("retention", arm)
        run("retention_effects", arm, "base")
        return arm

    def diagnose(arm):
        attempts = [
            ("checked_equations", arm, "development", protocol)
            for protocol in PROTOCOLS
        ]
        if "-12031-" in arm:
            attempts.extend(
                ("grounded_outcomes", str(horizon), protocol) for protocol in PROTOCOLS
            )
        attempts.append(("document_demo", "--arm", arm.removesuffix("-q8"), "--record"))
        failed = {}
        for command in attempts:
            try:
                run(*command)
            except RuntimeError as exc:
                failed[" ".join(command)] = str(exc)
        save(
            FOLDER / (arm + "-diagnostics.json"),
            {"attempts": attempts, "failed": failed},
        )

    first = measure(12031)
    result = selection(first, controls(horizon))
    save(FOLDER / "selection.json", result)
    diagnose(first)
    if not result["passed"]:
        print(
            "The source-grounded objective missed its registered first-seed criteria.",
            flush=True,
        )
        return
    second = measure(28019)
    diagnose(second)
    replicated = evidence(second)
    long = contrast(second, "base", "thinking-long")
    passed = (
        replicated["development_pass"]
        and long["primary"]["quality_threshold"]
        and long["service"]["speed_threshold"]
        and confirmations([first, second])["passed"]
    )
    save(
        FOLDER / "replication.json",
        {
            "first": first,
            "second": replicated,
            "long": long,
            "eligible_for_independent_endpoints": passed,
        },
    )
    if passed:
        for split in ("confirmation", "transfer"):
            for name in ("base", first, second):
                grade(name, split=split)
            for name in (first, second):
                run("compare", name, split)
        for name in ("base", first, second):
            run("evaluate", name, "field")
        calibration = read(OUT / "judgments/calibration.json")
        if calibration["passed"]:
            for name in (first, second):
                run("judge", "field", "--candidate", name)
        else:
            save(
                FOLDER / "field-grading.json",
                {
                    "status": "ungraded",
                    "reason": "Local pair judge failed its frozen calibration",
                    "calibration_sha256": digest(OUT / "judgments/calibration.json"),
                    "generated_arms": ["base", first, second],
                },
            )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    campaign()
