"""Compile the two authored clearance policies and serve their supported UTC questions."""

import argparse
import json
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from loopqwen.calendar_policy import answer, compile_schedule
from loopqwen.io import digest, read, save
from scripts.generalist_calendar_handoff import DEST, WORLDS


def write(document, folder):
    state = compile_schedule(document)
    path = folder / (state["source_sha256"] + ".json")
    save(path, state)
    return path


def benchmark():
    samples = []
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as t:
        for world in read(WORLDS):
            editions = world["editions"]
            paths = []
            # Build both revisions before opening either state to answer later queries.
            for e in editions:
                begin = time.perf_counter()
                path = write(e["document"], Path(t))
                paths.append((path, time.perf_counter() - begin))
            if paths[0][0] == paths[1][0]:
                raise ValueError("Revisions collided")
            for e, (path, build) in zip(editions, paths, strict=True):
                begin = time.perf_counter()
                state = read(path)
                restored = time.perf_counter() - begin
                timings = {}
                for n in (1, 4, 16, 64):
                    begin = time.perf_counter()
                    replies = [answer(state, e["questions"][i % 3]) for i in range(n)]
                    elapsed = time.perf_counter() - begin
                    if any(a != e["gold"][i % 3] for i, a in enumerate(replies)):
                        raise ValueError(world["id"])
                    timings[n] = elapsed
                samples.append(
                    {
                        "world": world["id"],
                        "source": state["source_sha256"],
                        "artifact": digest(path),
                        "state_bytes": path.stat().st_size,
                        "allocated_bytes": path.stat().st_blocks * 512,
                        "build_seconds": build,
                        "restore_seconds": restored,
                        "answers": [answer(state, q) for q in e["questions"]],
                        "warm_query_seconds": timings,
                    }
                )
    save(
        DEST / "keyed-system.json",
        {
            "sources": digest(WORLDS),
            "cohort_worlds": 32,
            "requests": 192,
            "correct": 192,
            "complete": 32,
            "seconds": time.perf_counter() - started,
            "state_bytes": sum(r["state_bytes"] for r in samples),
            "median_build": statistics.median(r["build_seconds"] for r in samples),
            "rows": samples,
            "scope": "Handwritten parser for the two published policy forms and six question templates. Compiles local times using BSD date. Both revisions serialized before restore. Resident Python process. Each Q repeats that edition's three fixed prompts, with one restore per edition. No accelerator or learned weights.",
        },
    )


def installed_example(cli):
    """Compare two manually authored editions with a new installed process per command."""
    cli = cli.resolve()
    source = Path("examples/procedure/dispatch-shift.txt")
    original = source.read_text()
    questions = (
        "At Escrow, when does eligibility end in UTC? Answer HH:MM.",
        "Can Escrow accept a 10:05 UTC submission under this edition? Reply YES or NO.",
        "When must Dispatch have its packet? Return HH:MM in UTC.",
        "Who signed this card?",
    )
    expected = (("09:55", "10:10"), ("NO", "YES"), ("15:30", "15:30"), (None, None))
    revised = original.replace("Edition 1.", "Edition 2.").replace("35 min.", "20 min.")
    return {
        "source": str(source),
        "example_sha256": digest(source),
        **installed_pair(cli, (original, revised), questions, expected),
    }


def installed_pair(cli, documents, questions, expected):
    cli = cli.resolve()
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    commands = []
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        module = subprocess.check_output(
            [
                cli.with_name("python"),
                "-I",
                "-c",
                "import loopqwen; print(loopqwen.__file__)",
            ],
            cwd=tmp,
            env=env,
            text=True,
        ).strip()
        if not Path(module).is_relative_to(cli.parents[1]):
            raise ValueError(
                "Expected a wheel installed inside the demonstration environment"
            )

        def run(*args):
            start = time.perf_counter()
            reply = json.loads(
                subprocess.check_output(
                    [cli, "procedure", "--store", "states", *args],
                    cwd=tmp,
                    env=env,
                    text=True,
                )
            )
            commands.append(
                {
                    "args": args,
                    "wall_seconds": time.perf_counter() - start,
                    "reply": reply,
                }
            )
            return reply

        path = tmp / "card.txt"
        path.write_text(documents[0])
        one = run("ingest", path.name, "--representation", "calendar")
        path.write_text(documents[1])
        two = run("revise", path.name, "--parent", one["revision"])
        path.unlink()
        stored = []
        for expected_parent, r in zip((None, one["revision"]), (one, two), strict=True):
            saved = tmp / "states" / (r["revision"] + ".json")
            state = read(saved)
            if (
                digest(saved) != r["revision"]
                or state["parent"] != expected_parent
                or set(state) != {"version", "parent", "calendar"}
            ):
                raise ValueError("Invalid stored revision")
            stored.append(state)
        for q, values in zip(questions, expected, strict=True):
            pair = run("compare", one["revision"], two["revision"], q)
            for reply, version, value in zip(pair, (one, two), values, strict=True):
                if (
                    reply["revision"],
                    reply["source_open"],
                    reply["artifact_bytes"],
                ) != (version["revision"], False, version["artifact_bytes"]):
                    raise ValueError("Wrong version or source boundary")
                actual = (reply["result"] or {}).get("value")
                if actual != value or reply["status"] != (
                    "answered" if value else "unsupported"
                ):
                    raise ValueError("Unexpected installed answer")
    return {
        "states": stored,
        "commands": commands,
        "installed_package": module,
        "answered": sum(v is not None for row in expected for v in row),
        "unsupported": sum(v is None for row in expected for v in row),
    }


def installed_panel(cli):
    cases = []
    begin = time.perf_counter()
    for w in read(WORLDS):
        old, new = w["editions"]
        if old["questions"] != new["questions"]:
            raise ValueError("Expected identical later questions")
        result = installed_pair(
            cli,
            (old["document"], new["document"]),
            old["questions"],
            list(zip(old["gold"], new["gold"], strict=True)),
        )
        cases.append({"world": w["id"], **result})
    times = [c["wall_seconds"] for w in cases for c in w["commands"]]
    return {
        "worlds": digest(WORLDS),
        "rows": cases,
        "complete": len(cases),
        "correct": sum(w["answered"] for w in cases),
        "artifact_bytes": sum(
            c["reply"]["artifact_bytes"] for w in cases for c in w["commands"][:2]
        ),
        "command_seconds": sum(times),
        "total_seconds": time.perf_counter() - begin,
        "scope": "Fresh process per ingest, revision and two-edition comparison. Three later questions per world. Source deleted before all queries. Total also includes driver, version verification and local file I/O.",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="task", required=True)
    sub.add_parser("benchmark")
    for command in ("demo", "installed-panel"):
        sub.add_parser(command).add_argument("--cli", type=Path, required=True)
    compile_cli = sub.add_parser("write")
    compile_cli.add_argument("document", type=Path)
    compile_cli.add_argument("folder", type=Path)
    ask = sub.add_parser("ask")
    ask.add_argument("state", type=Path)
    ask.add_argument("question")
    a = cli.parse_args()
    if a.task == "benchmark":
        benchmark()
    elif a.task == "installed-panel":
        print(json.dumps(installed_panel(a.cli), indent=2))
    elif a.task == "demo":
        print(json.dumps(installed_example(a.cli), indent=2))
    elif a.task == "write":
        print(write(a.document.read_text(), a.folder))
    else:
        print(json.dumps(answer(read(a.state), a.question)))
