"""Run a versioned audio handoff through the installed reader and check its output against WAV exports."""

import argparse
import hashlib
import json
import subprocess
import tempfile
import time
import wave
from fractions import Fraction
from pathlib import Path

from loopqwen import REVISION
from loopqwen.io import digest, read, save
from scripts.generalist_anchor_data import ACTORS as CONTINUATIONS
from scripts.generalist_anchor_data import EVAL_LIMIT
from scripts.generalist_filing_fit import ARMS as FILING_ARMS
from scripts.generalist_filing_fit import EVAL_LIMIT as FILING_LIMIT

DOCUMENT = Path("examples/procedure/audio-work-order.txt")
FOLDER = Path("docs/measurements/generalist/calculator-learning/audio")
ACTORS = tuple(
    read(Path("research/diagnostics/generalist/calculator-tatqa.json"))["actors"]
)
INSTALL = Path("outputs/generalist-audio/env/bin/loopqwen")
QUESTIONS = (
    "How long is the exported Marimba ident in seconds? Return the number.",
    "How long is the exported Reed ident in seconds? Return the number.",
    "Does the exported Marimba ident fit the short slot? Answer YES or NO.",
)
CAP = 192


def wav(directory, cue, frames, rate, first, last):
    source, edited = (
        directory / (cue + suffix + ".wav") for suffix in ("", "-trimmed")
    )
    # One channel, 8-bit PCM square wave. Same original bytes in both editions.
    period = 48 if cue == "Marimba" else 32
    pcm = bytes(192 if i % period < period // 2 else 64 for i in range(frames))
    with wave.open(str(source), "wb") as f:
        f.setparams((1, 1, rate, 0, "NONE", "not compressed"))
        f.writeframes(pcm)
    with wave.open(str(source), "rb") as src, wave.open(str(edited), "wb") as dst:
        dst.setparams(src.getparams())
        src.setpos(first)
        dst.writeframes(src.readframes(src.getnframes() - src.tell() - last))
    with wave.open(str(edited), "rb") as f:
        exported = f.readframes(f.getnframes())
        duration = Fraction(f.getnframes(), f.getframerate())
    if exported != pcm[first:-last] or duration != Fraction(
        frames - first - last, rate
    ):
        raise ValueError("WAV payload or measured duration differs from the edit")
    return {
        "duration": str(float(duration)),
        "source": digest(source),
        "export": digest(edited),
        "frames": len(exported),
        "rate": rate,
    }


def editions():
    before = DOCUMENT.read_text()
    amendment = "the last 3,000 frames"
    if before.count(amendment) != 1:
        raise ValueError("The authored audio amendment is not unique")
    return before, before.replace(amendment, "the last 9,000 frames")


def enroll():
    texts = editions()
    records = []
    with tempfile.TemporaryDirectory() as t:
        for text, tail in zip(texts, (3000, 9000), strict=True):
            records.append(
                {
                    "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "Marimba": wav(Path(t), "Marimba", 54000, 12000, 6000, tail),
                    "Reed": wav(Path(t), "Reed", 24000, 8000, 2000, 2000),
                }
            )
    old, new = records
    if (
        old["Reed"] != new["Reed"]
        or old["Marimba"]["source"] != new["Marimba"]["source"]
        or old["Marimba"]["export"] == new["Marimba"]["export"]
    ):
        raise ValueError("Amendment did not isolate one exported recording")
    for edition in records:
        length = edition["Marimba"]["duration"]
        edition["answers"] = [
            length,
            edition["Reed"]["duration"],
            "YES" if Fraction(length) <= Fraction("3.5") else "NO",
        ]
    pin = {
        "documents": records,
        "questions": QUESTIONS,
        "allowance": CAP,
        "actors": ACTORS,
        "scope": "One authored audio work order. PCM input creation, trimming and duration measurement are actual executions. The model receives the written transfer log and the later question.",
    }
    save(FOLDER / "enrollment.json", pin)
    return pin


def installed_commands(cli, tmp, guard):
    from loopqwen.worker import child_lease

    child = child_lease()
    child["env"].pop("PYTHONPATH", None)
    child["env"]["HF_HUB_OFFLINE"] = "1"
    module = subprocess.check_output(
        [
            cli.with_name("python"),
            "-I",
            "-c",
            "import loopqwen; print(loopqwen.__file__)",
        ],
        cwd=tmp,
        env=child["env"],
        text=True,
    ).strip()
    if not Path(module).is_relative_to(cli.parents[1]):
        raise ValueError("Demonstration is not using its installed package")
    commands = []

    def call(*args):
        start = time.monotonic()
        proc = subprocess.run(
            [cli, "procedure", "--store", tmp / "versions", *args],
            cwd=tmp,
            text=True,
            capture_output=True,
            check=True,
            timeout=55,
            **child,
        )
        commands.append(
            {"args": list(map(str, args)), "seconds": time.monotonic() - start}
        )
        if guard is not None:
            guard()
        return json.loads(proc.stdout)

    return commands, call


def run(arm, cli):
    from scripts.generalist_calculator_results import correct
    from scripts.generalist_fit import BUDGET, OUT, RELEASE
    from scripts.middle_depth_budget import worker

    from scripts.generalist_technical_rehearsal import ARMS as TECHNICAL, BOOK, LIMIT as TECHNICAL_LIMIT

    from scripts.generalist_decision_teacher import ARMS as PRESERVED, EVAL as DECISION_LIMIT

    budget = ("generalist-installed-audio", 150)
    additional = None
    if arm in CONTINUATIONS:
        from scripts.generalist_anchor_transfer import LIMIT, verify

        verify()
        budget, additional = EVAL_LIMIT, LIMIT
    elif arm in PRESERVED:
        budget, additional = DECISION_LIMIT, ("decision-installed-audio", 60)
    elif arm in (BOOK, *TECHNICAL.values()):
        budget, additional = TECHNICAL_LIMIT, ("technical-installed-audio", 120)
    elif arm in FILING_ARMS:
        budget = FILING_LIMIT
    elif arm not in ACTORS:
        raise ValueError(arm)
    cli = cli.resolve()
    enrollment = FOLDER / "enrollment.json"
    pin = read(enrollment)
    if (
        pin["questions"] != list(QUESTIONS)
        or pin["allowance"] != CAP
        or pin["actors"] != list(ACTORS)
    ):
        raise ValueError("Audio comparison differs from its frozen enrollment")
    weights = (
        None
        if arm == "base"
        else (RELEASE / (arm.removesuffix("-q8") + ".safetensors")).resolve()
    )
    release = digest(weights) if weights else REVISION
    [wheel] = cli.parents[2].glob("*.whl")
    if digest(wheel) != read(FOLDER / "install.json")["wheel"]:
        raise ValueError("Wrong installed wheel")
    if weights and release != read(weights.with_suffix(".json"))["sha256"]:
        raise ValueError("Adapter differs from its release manifest")
    result = FOLDER / (arm + ".json")
    identity = {
        "enrollment": digest(enrollment),
        "release": release,
        "wheel": digest(wheel),
    }
    if result.is_file():
        prior = read(result)
        if prior["identity"] != identity or len(prior["replies"]) != len(QUESTIONS) * 2:
            raise ValueError("Previously saved demonstration differs")
        return
    with (
        tempfile.TemporaryDirectory() as t,
        worker(
            "eval",
            "installed-audio-" + arm,
            root=OUT,
            budgets=BUDGET,
            group_budget=budget,
            additional_budget=additional,
        ) as guard,
    ):
        tmp = Path(t)
        commands, call = installed_commands(cli, tmp, guard)
        source = tmp / "handoff.txt"
        versions = []
        for text, row in zip(editions(), pin["documents"], strict=True):
            source.write_text(text)
            if digest(source) != row["text_sha256"]:
                raise ValueError("Authored edition changed")
            versions.append(
                call("revise", source, "--parent", versions[0]["revision"])
                if versions
                else call("ingest", source)
            )
        source.write_text("A different transfer now occupies this filename.")
        replies = []
        for i, q in enumerate(QUESTIONS):
            pair = call(
                "compare",
                *(v["revision"] for v in versions),
                q,
                "--reader",
                "generalist-chat",
                "--calculator",
                "--max-tokens",
                str(CAP),
                *(["--weights", weights] if weights else []),
            )
            for revision, v, reply in zip(
                pin["documents"], versions, pair, strict=True
            ):
                if (reply["revision"], reply["release"], reply["artifact_bytes"]) != (
                    v["revision"],
                    release,
                    v["artifact_bytes"],
                ):
                    raise ValueError("Unexpected version, weight or artifact size")
                gold = revision["answers"][i]
                answer = reply["answer"].strip()
                hit = correct(answer, gold, False) if i < 2 else answer.upper() == gold
                replies.append(
                    {
                        "gold": gold,
                        "correct": bool(hit and reply["finished"]),
                        "reply": reply,
                    }
                )
        save(
            result,
            {
                "identity": identity,
                "commands": commands,
                "replies": replies,
                "versions": versions,
                "complete": all(r["correct"] for r in replies),
            },
        )
        print(arm, sum(r["correct"] for r in replies), "of", len(replies))


if __name__ == "__main__":
    from scripts.generalist_decision_teacher import ARMS as PRESERVED
    from scripts.generalist_technical_rehearsal import ARMS as TECHNICAL, BOOK

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("enroll", *ACTORS, *CONTINUATIONS, *FILING_ARMS, BOOK, *TECHNICAL.values(), *PRESERVED))
    p.add_argument("--cli", type=Path, default=INSTALL)
    args = p.parse_args()
    enroll() if args.phase == "enroll" else run(args.phase, args.cli)
