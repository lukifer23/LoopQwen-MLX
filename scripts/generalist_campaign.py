"""Run the registered preference intervention and equal-budget controls on one native worker."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from loopqwen.io import read, save
from scripts.generalist_evaluate import serving_arm
from scripts.generalist_material import OUT
from scripts.generalist_operating_point import select
from scripts.generalist_select import evidence, freeze


def commands(logroot, receipt):
    logroot.mkdir(parents=True, exist_ok=True)
    disposition = read(receipt) if receipt.exists() else []

    def run(script, *args):
        command = [
            sys.executable,
            "-m",
            "scripts.generalist_" + script,
            *map(str, args),
        ]
        if any("/" in str(x) for x in args):
            raise ValueError(args)
        path = logroot / ("-".join([script, *map(str, args)]) + ".log")
        begin = time.monotonic()
        with path.open("a") as stream:
            rc = subprocess.run(
                command, check=False, stdout=stream, stderr=subprocess.STDOUT
            ).returncode
        disposition.append(
            {
                "command": command,
                "returncode": rc,
                "elapsed": time.monotonic() - begin,
                "local_log": str(path),
            }
        )
        save(receipt, disposition)
        print(rc, script, *args, flush=True)
        if rc:
            raise RuntimeError(f"Failed {script}. See {path}")

    def grade(variant, protocol="thinking", split="development"):
        args = (variant, split, "--protocol", protocol)
        run("evaluate", *args)
        run("score", *args)
        run("content", *args)

    return run, grade


def campaign(seed, replica_fit_only=False):
    parent = f"distilled-{seed}-4096"
    arm = select(parent)
    stage = f"{seed}-replica-fit" if replica_fit_only else str(seed)
    run, grade = commands(
        Path("outputs/generalist-campaign") / stage,
        OUT / "campaign" / (stage + ".json"),
    )

    def preference():
        run("evaluate", arm, "training-errors")
        run("mine", arm)
        run("pair_eval", parent)
        for n in (512, 2048):
            for stage in ("reference", "fit"):
                run(
                    "preference_fit",
                    stage,
                    "--parent",
                    parent,
                    "--miner",
                    arm,
                    "--seed",
                    seed,
                    "--until",
                    n,
                )
            short = f"preference-{seed}-{n}"
            run("recovery", short)
            precision = arm.removeprefix(parent)
            name = short + precision
            grade(name)
            run("compare", name, "development")
            run("retention", name)
            run("pair_eval", short, "--parent", parent)

    def finance():
        for name in ("base", arm):
            run("evaluate", name, "finance-interventions")
            run("finance", name)

    def budget(protocol):
        for name in ("base", arm):
            grade(name, protocol)
        run("compare", arm, "development", "--protocol", protocol)

    def controls():
        # Explicitly include same-precision stock and the untrained instruction tutor.
        grade("base-q4")
        if arm.endswith("-q8"):
            grade("base-q8")
        grade("instruct-q4")

    def fixed():
        for name in dict.fromkeys(
            ("base", "base-q4", "base-q8" if arm.endswith("-q8") else "base", arm)
        ):
            run("speed", name)
        run("cache", arm)

    def recurrence():
        single = arm + "-once"
        grade(single)
        run("compare", arm, "development", "--control", single)

    def stalls():
        for name in (arm, "base"):
            run("stalls", "enroll", name)
            run("stalls", "run", name)

    def qualification():
        run("judge", "calibrate")

    def practical():
        grade("strong-q4")
        run("compare", "strong-q4", "development")
        run("coqa", "strong-q4")
        name = f"preference-{seed}-2048" + arm.removeprefix(parent)
        if (OUT / "scores/development/thinking/batch-8" / (name + ".json")).is_file():
            run("compare", name, "development", "--control", "strong-q4")

    def interim_precision():
        if arm.endswith("-bf16"):
            grade(arm)
            run("compare", arm, "development")
            run("retention", arm)
        earlier = f"distilled-{seed}-1024-q8"
        grade(earlier)
        run("compare", earlier, "development")

    def supervised_precision():
        for horizon in (768, 3072):
            name = f"seed-{seed}-{horizon}-q8"
            grade(name)
            run("compare", name, "development")
            run("retention", name)

    def replicate():
        if seed != 12031:
            raise ValueError("The registered replication seeds are 12031 and 28019")
        frozen = freeze(seed, arm.removeprefix(parent), require_all=replica_fit_only)
        first = frozen["selected"]
        release, _ = serving_arm(first)
        family, _, horizon = release.stem.split("-")
        horizon = int(horizon)
        second = 28019
        run("fit", "--seed", second, "--until", horizon if family == "seed" else 3072)
        if family in ("distilled", "preference"):
            run(
                "distill",
                "fit",
                "--seed",
                second,
                "--until",
                horizon if family == "distilled" else 4096,
            )
        if family == "preference":
            for stage in ("reference", "fit"):
                run(
                    "preference_fit",
                    stage,
                    "--parent",
                    f"distilled-{second}-4096",
                    "--miner",
                    arm,
                    "--seed",
                    second,
                    "--until",
                    horizon,
                )
        replica = first.replace(str(seed), str(second), 1)
        second_release, _ = serving_arm(replica)
        run("recovery", second_release.stem)
        if replica_fit_only:
            return
        grade(replica)
        run("compare", replica, "development")
        run("retention", replica)
        second_result = evidence(replica)
        passes = (
            frozen["winner"]["development_pass"] and second_result["development_pass"]
        )
        save(
            OUT / "selection" / "replication.json",
            {
                "first": first,
                "second": second_result,
                "eligible_for_independent_endpoints": passes,
            },
        )
        if not passes:
            return
        for name in ("base", first, replica):
            grade(name, "thinking-long")
        for name in (first, replica):
            run("compare", name, "development", "--protocol", "thinking-long")
        for split in ("confirmation", "transfer"):
            for name in ("base", first, replica):
                grade(name, split=split)
            for name in (first, replica):
                run("compare", name, split)
        for name in ("base", first, replica):
            run("evaluate", name, "field")
        for name in (first, replica):
            run("judge", "field", "--candidate", name)

    if replica_fit_only:
        return replicate()

    # Independent controls still execute if a measured candidate or a judge fails.
    failures = []
    for label, task in (
        ("installed generalist", lambda: run("installed", arm)),
        ("intervene on stalled reasoning", stalls),
        ("precision", interim_precision),
        ("fixed token workload", fixed),
        ("same-weight recurrence", recurrence),
        ("long thinking", lambda: budget("thinking-long")),
        ("mining and preference", preference),
        ("earlier supervised releases at eight bits", supervised_precision),
        ("finance", finance),
        ("plain", lambda: budget("plain")),
        ("controls", controls),
        ("judge calibration", qualification),
        ("larger local comparator", practical),
        ("independent fit replication", replicate),
    ):
        try:
            task()
        except (
            RuntimeError,
            ValueError,
            FileNotFoundError,
            subprocess.CalledProcessError,
        ) as exc:
            failures.append((label, str(exc)))
            print(label, str(exc), flush=True)
    if failures:
        raise RuntimeError(failures)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=12031)
    p.add_argument(
        "--replica-fit-only",
        action="store_true",
        help="Fit the independently seeded frozen recipe without opening predictions.",
    )
    campaign(**vars(p.parse_args()))
