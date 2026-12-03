"""Fit and compare matched reasoning and answer objectives after the generalist selection."""

import argparse
from pathlib import Path

import psutil

from loopqwen.io import digest, read, save
from scripts.generalist_campaign import commands
from scripts.generalist_fit import RELEASE
from scripts.generalist_material import OUT
from scripts.generalist_qualification import confirmations
from scripts.generalist_select import evidence


def wait_for_predecessor(pid):
    process = psutil.Process(pid)
    if process.cmdline()[1:] != [
        "-m",
        "scripts.generalist_campaign",
        "--seed",
        "12031",
    ]:
        raise ValueError("Expected the first generalist campaign")
    print("Waiting for first campaign", pid, process.create_time(), flush=True)
    process.wait()


def campaign(fit_pair_only=False):
    if fit_pair_only:
        first = read(OUT / "selection/12031.json")["selected"]
        record = confirmations([first, first.replace("-12031-", "-28019-", 1)])
        first_results = record["arms"][first]
        if any("missing" in r for r in first_results.values()) or all(
            r["qualified"] for r in first_results.values()
        ):
            raise ValueError(
                "Starting the other objective early requires a measured first-seed failure of the broad content criterion"
            )
    else:
        previous = read(OUT / "selection/replication.json")
        if (
            previous["eligible_for_independent_endpoints"]
            and confirmations([previous["first"], previous["second"]["arm"]])["passed"]
        ):
            print("First campaign qualified for independent evaluation.")
            return
    root = OUT / "trajectory-campaign"
    receipt = root / "commands.json"
    run, grade = commands(Path("outputs/generalist-trajectory"), receipt)

    def train(mode, seed, horizon):
        tag = f"trajectory-{mode}-{seed}-{horizon}"
        release = RELEASE / (tag + ".safetensors")
        if not release.exists():
            run("trajectory_fit", mode, "--seed", seed, "--until", horizon)
        if horizon == 128:
            return
        meta = read(release.with_suffix(".json"))
        if digest(release) != meta["sha256"]:
            raise ValueError(f"Released weights changed for {tag}")
        recovery = OUT / "verified-resume" / (tag + ".json")
        if not recovery.exists() or read(recovery)["release"] != meta["sha256"]:
            run("recovery", tag)
        return tag + "-q8"

    def evaluate(arm, protocol="thinking"):
        grade(arm, protocol)
        run("compare", arm, "development", "--protocol", protocol)
        if protocol == "thinking":
            run("retention", arm)
        run("coqa", arm, "--protocol", protocol)

    def paired(horizon):
        arms = [train(mode, 12031, horizon) for mode in ("full", "answer")]
        for arm in arms:
            for protocol in ("thinking", "thinking-long"):
                evaluate(arm, protocol)
        for protocol in ("thinking", "thinking-long"):
            run(
                "compare",
                arms[0],
                "development",
                "--control",
                arms[1],
                "--protocol",
                protocol,
            )
        return arms

    def elapsed():
        return sum(row["elapsed"] for row in read(receipt)) if receipt.is_file() else 0

    # Both losses see and project identical tokens. The full model also learns
    # the work that precedes the close-thought delimiter.
    for mode in ("full", "answer"):
        if not (OUT / "trajectory-fit" / f"trajectory-{mode}-12031-128.json").exists():
            train(mode, 12031, 128)
    pilot = sum(
        read(OUT / "trajectory-fit" / f"trajectory-{mode}-12031-128.json")["seconds"]
        for mode in ("full", "answer")
    )
    if fit_pair_only:
        for mode in ("full", "answer"):
            train(mode, 12031, 512)
        return
    arms = paired(512)
    by512 = sum(
        read(OUT / "trajectory-fit" / f"trajectory-{mode}-12031-512.json")["seconds"]
        for mode in ("full", "answer")
    )
    generation = [
        read(OUT / "scores/development/thinking/batch-8" / (a + ".json"))["seconds"]
        for a in arms
    ]
    # Reserve both actual serving allowances for both releases.
    generation.extend(
        read(OUT / "scores/development/thinking-long/batch-8" / (a + ".json"))[
            "seconds"
        ]
        for a in arms
    )
    projected = 1536 * max(pilot / 128, by512 / 512) + 1.25 * sum(generation)
    decision = root / "horizon.json"
    if decision.exists():
        extend = read(decision)["extend"]
    else:
        consumed = elapsed()
        extend = consumed + projected <= 5400
        save(
            decision,
            {
                "pilot_pair_seconds": pilot,
                "pair_512_seconds": by512,
                "consumed_worker_command_seconds": consumed,
                "projected_additional_seconds": projected,
                "budget_seconds": 5400,
                "extend": extend,
            },
        )
    if extend:
        arms.extend(paired(2048))

    def rank(r):
        return (
            r["development_pass"],
            r["prose_ok"],
            r["worst_domain_gain"],
            r["macro"],
            -r["seconds"],
        )

    records = [evidence(a) for a in arms]
    best = max(records, key=rank)
    arm = best["arm"]
    long_effect = read(OUT / "comparison/development/thinking-long" / (arm + ".json"))
    pass_long = (
        long_effect["primary"]["quality_threshold"]
        and long_effect["screen"]["macro_gain"] > 0
    )
    save(
        root / "selection.json",
        {
            "arms": records,
            "selected": best,
            "long": long_effect,
            "eligible_for_replication": best["development_pass"] and pass_long,
        },
    )
    if not best["development_pass"] or not pass_long:
        return

    seed = 28019
    for stage, horizon in (("fit", 3072), ("distill", 4096)):
        family = "seed" if stage == "fit" else "distilled"
        if not (RELEASE / f"{family}-{seed}-{horizon}.safetensors").exists():
            args = ["fit"] if stage == "distill" else []
            run(stage, *args, "--seed", seed, "--until", horizon)
    _, mode, _, steps, _ = arm.split("-")
    second = train(mode, seed, int(steps))
    for protocol in ("thinking", "thinking-long"):
        evaluate(second, protocol)
    repl = evidence(second)
    long2 = read(OUT / "comparison/development/thinking-long" / (second + ".json"))
    passes = (
        repl["development_pass"]
        and long2["primary"]["quality_threshold"]
        and long2["screen"]["macro_gain"] > 0
    )
    content = confirmations([arm, second])
    passes = passes and content["passed"]
    save(
        root / "replication.json",
        {"arm": repl, "long": long2, "eligible_for_independent_endpoints": passes},
    )
    if passes:
        for split in ("confirmation", "transfer"):
            for name in ("base", arm, second):
                grade(name, split=split)
            for name in (arm, second):
                run("compare", name, split)
        for name in ("base", arm, second):
            run("evaluate", name, "field")
        for name in (arm, second):
            run("judge", "field", "--candidate", name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--after-pid", type=int)
    cli.add_argument(
        "--fit-pair-only",
        action="store_true",
        help="Complete the first two registered fits after a measured first-seed domain/content miss, without selecting on new answers.",
    )
    args = cli.parse_args()
    if args.after_pid is not None:
        wait_for_predecessor(args.after_pid)
    campaign(args.fit_pair_only)
