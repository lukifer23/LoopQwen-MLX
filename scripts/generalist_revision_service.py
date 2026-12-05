"""Price original and amended work through isolated installed CLI processes."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

from loopqwen.io import digest, read, save
from loopqwen.worker import child_lease
from scripts.generalist_calculator_results import ACTORS, correct, paired
from scripts.generalist_exhibit_retrieval import INDEX
from scripts.generalist_fit import BUDGET, RELEASE
from scripts.generalist_material import OUT
from scripts.generalist_revision_calculation import (
    DESIGN,
    DEST,
    PANEL,
    SPLIT,
    TRANSFER,
    native_release,
)
from scripts.middle_depth_budget import worker


def installed():
    return (
        Path("outputs") / ("reader-" + read(DEST / "install.json")["wheel"][:16])
    ).resolve()


ARM = ACTORS[-1]
LIMIT = ("generalist-revision-calculation-service", 1200)


def run():
    install_dir = installed()
    receipt = read(DEST / "install.json")
    [wheel] = install_dir.glob("*.whl")
    if digest(wheel) != receipt["wheel"]:
        raise ValueError("Installed wheel differs")
    weights = (RELEASE / (ARM.removesuffix("-q8") + ".safetensors")).resolve()
    cli = install_dir / "env/bin/loopqwen"
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    env.pop("PYTHONPATH", None)
    package = subprocess.check_output(
        [
            cli.parent / "python",
            "-I",
            "-c",
            "import loopqwen; print(loopqwen.__file__)",
        ],
        text=True,
    ).strip()
    if not Path(package).is_relative_to(install_dir / "env"):
        raise ValueError("Expected the isolated install")
    for split, worlds in (("exhibits", PANEL), (SPLIT, TRANSFER)):
        for number, world in enumerate(read(worlds)["worlds"][:12]):
            dest = DEST / "timing" / split / f"{number:02d}.json"
            identity = dict(
                id=world["id"],
                wheel=receipt["wheel"],
                release=digest(weights),
                design=digest(DESIGN),
                worlds=digest(worlds),
                index=digest(INDEX),
            )
            if not dest.exists():
                with (
                    worker(
                        "eval",
                        f"revision-calculation/{split}/{number}",
                        root=OUT,
                        budgets=BUDGET,
                        group_budget=LIMIT,
                    ) as guard,
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    root = Path(tmp)
                    lease = child_lease()
                    lease["env"] = {
                        **env,
                        **{
                            k: v
                            for k, v in lease["env"].items()
                            if k.startswith("LOOPQWEN_")
                        },
                    }

                    def command(*args):
                        guard(force=True)
                        start = time.perf_counter()
                        p = subprocess.run(
                            [cli, "procedure", "--store", root / "sources", *args],
                            cwd=root,
                            capture_output=True,
                            text=True,
                            timeout=60,
                            **lease,
                        )
                        elapsed = time.perf_counter() - start
                        if p.returncode:
                            raise RuntimeError(p.stderr[-1600:])
                        return json.loads(p.stdout), elapsed

                    source = root / "source.txt"
                    editions = []
                    for edition in (0, 1):
                        source.write_text(
                            world["forks"][2 * edition]["prompt"].rsplit("\n\n", 1)[0]
                        )
                        editions.append(
                            command(
                                "revise", source, "--parent", editions[0][0]["revision"]
                            )
                            if edition
                            else command("ingest", source)
                        )
                    source.write_text(
                        "Unrelated replacement for the consumed input file."
                    )
                    replies = []
                    for edition in (0, 1):
                        for q in (0, 1):
                            fork = world["forks"][2 * edition + q]
                            question = fork["prompt"].rsplit("\n\n", 1)[1]
                            for mode in (
                                ("cached", "fresh")
                                if (number + q + edition) % 2
                                else ("fresh", "cached")
                            ):
                                options = (
                                    ["--calculation-cache", root / "programs"]
                                    if mode == "cached"
                                    else []
                                )
                                out, seconds = command(
                                    "ask",
                                    editions[edition][0]["revision"],
                                    question,
                                    "--reader",
                                    "exhibit-grounded",
                                    "--weights",
                                    weights,
                                    "--example-index",
                                    INDEX.resolve(),
                                    *options,
                                )
                                if out["revision"] != editions[edition][0]["revision"]:
                                    raise ValueError("Consumed the wrong edition")
                                replies.append(
                                    dict(
                                        mode=mode,
                                        edition=edition,
                                        query=q,
                                        seconds=seconds,
                                        output=out,
                                        gold=fork["gold"],
                                        correct=correct(
                                            out["answer"], fork["gold"], q == 0
                                        ),
                                    )
                                )
                    save(
                        dest,
                        dict(
                            identity=identity,
                            editions=editions,
                            replies=replies,
                            cache_bytes=sum(
                                p.stat().st_size
                                for p in (root / "programs").glob("*.json")
                            ),
                        ),
                    )
    summarize()


def summarize():
    receipt = read(DEST / "install.json")
    prices = {}
    cards = {}
    for split, worlds in (("exhibits", PANEL), (SPLIT, TRANSFER)):
        release = native_release(ARM, split)
        totals = Counter()
        fresh, cached = {}, {}
        for number, world in enumerate(read(worlds)["worlds"][:12]):
            dest = DEST / "timing" / split / f"{number:02d}.json"
            identity = dict(
                id=world["id"],
                wheel=receipt["wheel"],
                release=release,
                design=digest(DESIGN),
                worlds=digest(worlds),
                index=digest(INDEX),
            )
            record = read(dest)
            if record["identity"] != identity or len(record["replies"]) != 8:
                raise ValueError("Timing panel identity changed")
            parent = None
            for edition, (rec, _) in enumerate(record["editions"]):
                doc = world["forks"][2 * edition]["prompt"].rsplit("\n\n", 1)[0]
                body = json.dumps(
                    dict(version=1, parent=parent, text=doc),
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode()
                revision = hashlib.sha256(body).hexdigest()
                if (rec["revision"], rec["parent"], rec["artifact_bytes"]) != (
                    revision,
                    parent,
                    len(body),
                ):
                    raise ValueError(
                        "Installed edition differs from the enrolled public document"
                    )
                parent = revision
            for r in record["replies"]:
                ed, q = r["edition"], r["query"]
                fork = world["forks"][2 * ed + q]
                output = r["output"]
                if (
                    output["revision"],
                    output["question"],
                    r["gold"],
                    r["correct"],
                ) != (
                    record["editions"][ed][0]["revision"],
                    fork["prompt"].rsplit("\n\n", 1)[1],
                    fork["gold"],
                    correct(output["answer"], fork["gold"], q == 0),
                ):
                    raise ValueError("Installed question, grade or source differs")
            totals["cache_bytes"] += record["cache_bytes"]
            totals["source_bytes"] += sum(
                e[0]["artifact_bytes"] for e in record["editions"]
            )
            totals["ingest_seconds"] += sum(e[1] for e in record["editions"])
            for mode, groups in (("fresh", fresh), ("cached", cached)):
                rows = [r for r in record["replies"] if r["mode"] == mode]
                if {(r["edition"], r["query"]) for r in rows} != {
                    (0, 0),
                    (0, 1),
                    (1, 0),
                    (1, 1),
                }:
                    raise ValueError("Incomplete installed forks")
                groups[world["id"]] = all(r["correct"] for r in rows)
                for r in rows:
                    totals[f"{mode}_{r['edition']}_seconds"] += r["seconds"]
                    totals[f"{mode}_model_calls"] += r["output"]["model_invoked"]
            print(split, number, sum(fresh.values()), sum(cached.values()), flush=True)
        cards[split] = dict(
            fresh=sum(fresh.values()),
            cached=sum(cached.values()),
            paired=paired(cached, fresh),
            groups=len(cached),
        )
        prices[split] = totals
    save(
        DEST / "service.json",
        dict(
            design=digest(DESIGN),
            wheel=receipt["wheel"],
            totals=prices,
            complete=cards,
            scope="Fresh-process wall times include restore, model loading when invoked, answer delivery, and cache access. Source ingestion is common. Times are from the first twelve enrollment units in each publisher.",
        ),
    )
    print(prices, cards, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", choices=("measure", "summarize"))
    phase = parser.parse_args().phase
    if phase is not None:
        (run if phase == "measure" else summarize)()
    else:
        from scripts.generalist_campaign import commands

        dispatch, _ = commands(
            Path("outputs/generalist-revision-reader-timing"),
            DEST / "service-commands.json",
        )
        dispatch("revision_service", "measure")
