"""Run both calculation fits and their independent controls on the exclusive native worker."""

import argparse
import json
from pathlib import Path

import psutil

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_data import DESIGN, PIN, TRAIN
from scripts.generalist_calculator_results import ACTORS, FOLDER
from scripts.generalist_campaign import commands
from scripts.generalist_fit import RELEASE


def run_campaign(phase):
    pin = read(PIN)
    if (
        read(FOLDER / "qualification.json")["pin"] != digest(PIN)
        or pin["training"] != digest(TRAIN)
        or pin["design"] != digest(DESIGN)
    ):
        raise ValueError(
            "Qualify the registered sources and public execution interface before dispatch"
        )
    run, grade = commands(
        Path("outputs/generalist-calculator-learning") / phase,
        FOLDER / (phase + "-commands.json"),
    )
    failures = {}

    def attempt(name, fn):
        try:
            fn()
        except (RuntimeError, ValueError, OSError) as exc:
            failures[name] = str(exc)

    def train(mode, actor):
        path = RELEASE / (actor.removesuffix("-q8") + ".safetensors")
        if not path.is_file():
            run("calculator_fit", mode)
        meta = read(path.with_suffix(".json"))
        if (
            meta["sha256"] != digest(path)
            or meta["updates"] != 2048
            or meta["identity"]["cohort"] != pin["training"]
        ):
            raise ValueError("Different release")
        run("recovery", actor.removesuffix("-q8"))

    def measure(actor):
        run("evaluate", actor, "calculator-exhibits")
        run("calculator_results", "exhibits", "--arm", actor)
        if actor in ACTORS[2:]:
            grade(actor)
        run("calculator_results", "ordinary", "--arm", actor)
        for stage in ("score", "content"):
            run(stage, actor, "development", "--protocol", "thinking-calculator")
        if actor in ACTORS[2:]:
            run(
                "compare",
                actor,
                "development",
                "--protocol",
                "thinking-calculator",
                "--control",
                actor,
                "--control-protocol",
                "thinking",
            )
            run("retention", actor)
            run("retention_effects", actor, "base")

    if phase in ("controls", "all"):
        for actor in ACTORS[:2]:
            attempt(actor, lambda a=actor: measure(a))
    if phase in ("fit", "all"):
        for mode, actor in zip(("scalar", "program"), ACTORS[2:], strict=True):
            attempt(mode, lambda m=mode, a=actor: train(m, a))
    if phase in ("evaluate", "all"):
        for actor in ACTORS[2:]:
            if (RELEASE / (actor.removesuffix("-q8") + ".safetensors")).is_file():
                attempt(actor, lambda a=actor: measure(a))
            else:
                failures[actor] = "Full fitted release unavailable"
        if not failures:
            for actor in ACTORS[2:]:
                for control in ACTORS[:2]:
                    run(
                        "compare",
                        actor,
                        "development",
                        "--protocol",
                        "thinking-calculator",
                        "--control",
                        control,
                    )
                run("compare", actor, "development", "--control", "base")
            run(
                "compare",
                ACTORS[-1],
                "development",
                "--protocol",
                "thinking-calculator",
                "--control",
                ACTORS[-2],
            )
            run("calculator_results", "report")
    save(
        FOLDER / (phase + "-disposition.json"),
        {"pin": digest(PIN), "phase": phase, "failures": failures},
    )
    if failures:
        raise RuntimeError(json.dumps(failures))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=("controls", "fit", "evaluate", "all"))
    cli.add_argument(
        "--after-trajectory-pid",
        type=int,
        help="Wait for the specified already-running registered trajectory campaign",
    )
    args = cli.parse_args()
    if args.after_trajectory_pid is not None:
        owner = psutil.Process(args.after_trajectory_pid)
        if (
            owner.cmdline()[1:4]
            != ["-u", "-m", "scripts.generalist_trajectory_campaign"]
            or "--after-pid" not in owner.cmdline()
        ):
            raise ValueError("Expected the registered whole trajectory campaign")
        print(
            "Awaiting the trajectory worker", owner.pid, owner.create_time(), flush=True
        )
        owner.wait()
    run_campaign(args.phase)
