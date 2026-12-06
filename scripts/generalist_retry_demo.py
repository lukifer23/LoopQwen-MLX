"""Exercise a fresh wheel on two authored matinee editions, with and without a second attempt."""

import argparse
import tempfile
from contextlib import nullcontext
from pathlib import Path

from loopqwen import REVISION
from loopqwen.io import digest, read, save
from scripts.generalist_audio_work_order import installed_commands
from scripts.generalist_fit import RELEASE
from scripts.generalist_service_retry import ARMS, DEST

SOURCE = Path("examples/procedure/matinee-booking.txt")
INSTALL = Path("outputs/generalist-service-retry/installed/env/bin/loopqwen")
STUDY = DEST / "matinee"
READERS = (ARMS[0], "base")
QUESTIONS = [
    "How many seats are available to the tour? Reply with the number alone.",
    "Can a tour of 66 people be admitted as one party? Reply YES or NO.",
    "Which pickup desk should the tour use? Give just the name.",
]


def design(destination=DEST, readers=READERS):
    original = SOURCE.read_text()
    amended = original.replace("edition one", "edition two").replace(
        "84 people", "88 people"
    )
    if original.count("84 people") != 1 or original.count("edition one") != 1:
        raise ValueError("Cannot locate amendment in the booking record")
    caps = [n - 12 - 8 for n in (84, 88)]
    return {
        "documents": [original, amended],
        "source": digest(SOURCE),
        "questions": QUESTIONS,
        "gold": [
            [str(v) for v in caps],
            ["YES" if v >= 66 else "NO" for v in caps],
            ["Cedar", "Cedar"],
        ],
        "install": digest(destination / "install.json"),
        "readers": list(readers),
        "cap": 128,
        "evaluation_worker_seconds": 90,
        "scope": "New manually authored work order, chosen after the first compact release on ordinary development. Saved raw text remains available inside each revision. Each source file is deleted before asking. The two presentations of each question are forks of different editions of one work order, a single independent source. Replay a separate ordinary greedy query to check the first attempt in the installed comparison. A response receives credit if it is finished and the trimmed final string matches, ignoring case.",
    }


def run(arm, cli, replay=None, *, destination=DEST, readers=READERS, budget=None):
    from scripts.middle_depth_budget import worker

    study = destination / "matinee"
    pin = read(study / "enrollment.json")
    if pin != design(destination, readers) or arm not in readers:
        raise ValueError("Changed installed demonstration")
    cli = cli.resolve()
    [wheel] = cli.parents[2].glob("*.whl")
    if digest(wheel) != read(destination / "install.json")["wheel"]:
        raise ValueError("Different installed release")
    weights = (
        (RELEASE / (arm.removesuffix("-q8") + ".safetensors")).resolve()
        if arm != "base"
        else None
    )
    model = digest(weights) if weights else REVISION
    target = study / (arm + ".json") if replay is None else replay
    if replay is not None and (
        target.exists() or target.resolve().is_relative_to(destination.resolve())
    ):
        raise ValueError("Use a fresh replay transcript outside the archive")
    if target.is_file():
        receipt = read(target)
        if receipt["model"] != model or receipt["design"] != digest(
            study / "enrollment.json"
        ):
            raise ValueError(target)
        return
    native = (
        worker(
            "eval",
            "installed-retry-" + arm,
            root=destination if budget else study,
            budgets=budget or {"eval": pin["evaluation_worker_seconds"]},
            group_budget=("installed-matinee", pin["evaluation_worker_seconds"])
            if budget
            else None,
        )
        if replay is None
        else nullcontext()
    )
    with native as guard, tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        commands, call = installed_commands(cli, root, guard)
        file = root / "matinee.txt"
        file.write_text(pin["documents"][0])
        initial = call("ingest", file)
        file.write_text(pin["documents"][1])
        amendment = call("revise", file, "--parent", initial["revision"])
        file.unlink()
        versions = [initial, amendment]
        keys = [r["revision"] for r in versions]
        args = ["--reader", "generalist-chat", "--max-tokens", str(pin["cap"])]
        if weights:
            args.extend(["--weights", weights])
        before = call("ask", keys[0], QUESTIONS[0], *args, "--calculator")
        observed = []
        for question, expected in zip(QUESTIONS, pin["gold"], strict=True):
            replies = call("compare", *keys, question, *args, "--checked-retry")
            for key, edition, reply, gold in zip(
                keys, versions, replies, expected, strict=True
            ):
                if (
                    reply["revision"] != key
                    or reply["release"] != model
                    or reply["artifact_bytes"] != edition["artifact_bytes"]
                ):
                    raise ValueError("Different weights or revision")
                select = reply["answer_selection"]
                answer = select["second" if select["retry"] else "first"]["answer"]
                if answer != reply["answer"]:
                    raise ValueError("Served answer differs from selection")
                observed.append(
                    {
                        "reply": reply,
                        "gold": gold,
                        "correct": reply["finished"]
                        and answer.strip().casefold() == gold.casefold(),
                    }
                )
        first = observed[0]["reply"]["answer_selection"]
        matches = (
            before["answer"] == first["first"]["answer"]
            and before["generated_tokens"] == first["generated_tokens"][0]
        )
        save(
            target,
            {
                "design": digest(study / "enrollment.json"),
                "model": model,
                "versions": versions,
                "plain_greedy": before,
                "first_answer_parity": matches,
                "rows": observed,
                "correct": sum(r["correct"] for r in observed),
                "commands": commands,
                "wall_seconds": sum(c["seconds"] for c in commands),
            },
        )
        print(
            arm,
            sum(r["correct"] for r in observed),
            "/ 6",
            "first-answer parity",
            matches,
            flush=True,
        )
        if not matches:
            raise ValueError("Installed ordinary greedy first answer changed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase")
    cli.add_argument("--cli", type=Path)
    cli.add_argument("--modulation", action="store_true")
    cli.add_argument("--replay", type=Path)
    a = cli.parse_args()
    destination, readers, executable, budget = DEST, READERS, INSTALL, None
    if a.modulation:
        from scripts.generalist_modulation_fit import ARMS as MODULATED
        from scripts.generalist_modulation_fit import DEST as MODULATION
        from scripts.generalist_modulation_fit import LIMITS

        destination, readers, budget = MODULATION, MODULATED[:2], LIMITS
        wheel = read(destination / "install.json")["wheel"]
        executable = Path("outputs") / ("reader-" + wheel[:16]) / "env/bin/loopqwen"
    if a.phase == "enroll":
        save(destination / "matinee/enrollment.json", design(destination, readers))
    elif a.phase not in readers:
        cli.error("Select one of the enrolled readers: " + ", ".join(readers))
    else:
        run(
            a.phase,
            a.cli or executable,
            a.replay,
            destination=destination,
            readers=readers,
            budget=budget,
        )
