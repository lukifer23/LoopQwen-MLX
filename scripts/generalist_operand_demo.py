"""Run a pinned clearance amendment from two durable editions in the installed CLI."""

import argparse
import tempfile
from contextlib import nullcontext
from pathlib import Path

from loopqwen import REVISION
from loopqwen.io import digest, read, save
from scripts.generalist_audio_work_order import FOLDER as AUDIO
from scripts.generalist_audio_work_order import installed_commands
from scripts.generalist_calendar_handoff import WORLDS
from scripts.generalist_fit import BUDGET, OUT, RELEASE
from scripts.generalist_operand_data import ARMS, EVAL, FOLDER
from scripts.middle_depth_budget import worker

INSTALL = Path("outputs/generalist-operand/installed/env/bin/loopqwen")
DEST = FOLDER / "installed-calendar"
PIN = DEST / "enrollment.json"
READERS = ("base", *ARMS[:2])
LIMIT = ("operand-calendar-installed", 85)


def enrollment():
    world = next(
        w
        for w in read(WORLDS)
        if [e["gold"][1] for e in w["editions"]] == ["NO", "YES"]
    )
    return {
        "worlds": digest(WORLDS),
        "world": world,
        "actors": list(READERS),
        "cap": 384,
        "worker_seconds": LIMIT[1],
        "wheel": read(AUDIO / "install.json")["wheel"],
        "selection": "First NO to YES world in the fixed generation order. Secondary installed service check, selected before the calendar scores.",
    }


def run(arm, cli, replay=None):
    pin = read(PIN)
    if pin != enrollment():
        raise ValueError("Installed demo enrollment changed")
    editions = pin["world"]["editions"]
    if editions[0]["questions"] != editions[1]["questions"]:
        raise ValueError("Fork questions must be identical across editions")
    cli = cli.resolve()
    [wheel] = cli.parents[2].glob("*.whl")
    if digest(wheel) != pin["wheel"]:
        raise ValueError("Installed wheel differs")
    weights = (
        None
        if arm == "base"
        else (RELEASE / (arm.removesuffix("-q8") + ".safetensors")).resolve()
    )
    release = digest(weights) if weights else REVISION
    if weights and release != read(weights.with_suffix(".json"))["sha256"]:
        raise ValueError("Adapter differs")
    identity = {"release": release, "wheel": pin["wheel"], "enrollment": digest(PIN)}
    result = DEST / (arm + ".json") if replay is None else replay
    if replay is not None and (
        replay.resolve().is_relative_to(OUT.resolve()) or replay.exists()
    ):
        raise ValueError(
            "Select a new replay transcript outside the measurement archive"
        )
    if result.exists():
        d = read(result)
        if d["identity"] != identity or len(d["replies"]) != 6:
            raise ValueError(result)
        return
    with (
        (
            nullcontext()
            if replay is not None
            else worker(
                "eval",
                "installed-calendar-" + arm,
                root=OUT,
                budgets=BUDGET,
                group_budget=EVAL,
                additional_budget=LIMIT,
            )
        ) as guard,
        tempfile.TemporaryDirectory() as t,
    ):
        tmp = Path(t)
        commands, call = installed_commands(cli, tmp, guard)
        source = tmp / "handoff.txt"
        versions = []
        for edition in editions:
            source.write_text(edition["document"])
            versions.append(
                call("revise", source, "--parent", versions[0]["revision"])
                if versions
                else call("ingest", source)
            )
        if versions[0]["revision"] == versions[1]["revision"]:
            raise ValueError("Identical revision IDs")
        source.write_text("Unrelated replacement. Both desks closed.")
        replies = []
        for i, question in enumerate(editions[0]["questions"]):
            answers = call(
                "compare",
                *(v["revision"] for v in versions),
                question,
                "--reader",
                "generalist-chat",
                "--calculator",
                "--max-tokens",
                str(pin["cap"]),
                *(["--weights", weights] if weights else []),
            )
            for v, edition, reply in zip(versions, editions, answers, strict=True):
                if (reply["revision"], reply["release"], reply["artifact_bytes"]) != (
                    v["revision"],
                    release,
                    v["artifact_bytes"],
                ):
                    raise ValueError("Served the wrong revision or release")
                gold = edition["gold"][i]
                replies.append(
                    {
                        "gold": gold,
                        "reply": reply,
                        "correct": reply["finished"]
                        and reply["answer"].strip().upper() == gold,
                    }
                )
        save(
            result,
            {
                "identity": identity,
                "versions": versions,
                "commands": commands,
                "replies": replies,
                "complete": all(r["correct"] for r in replies),
            },
        )
        print(arm, sum(r["correct"] for r in replies), "of", len(replies), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=("enroll", *READERS))
    cli.add_argument("--cli", type=Path, default=INSTALL)
    cli.add_argument(
        "--replay",
        type=Path,
        help="Run a new independent demonstration and write its transcript outside the campaign archive.",
    )
    args = cli.parse_args()
    if args.arm == "enroll":
        save(PIN, enrollment())
    else:
        run(args.arm, args.cli, args.replay)
