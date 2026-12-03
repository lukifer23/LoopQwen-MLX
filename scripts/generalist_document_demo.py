"""Evaluate installed natural-language readers on a new purchasing amendment and a stable fork."""

import argparse
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

from loopqwen import REVISION
from loopqwen.calculator_tool import execute
from loopqwen.io import digest, save
from loopqwen.worker import child_lease
from scripts.generalist_document_install import DEFAULT
from scripts.generalist_fit import BUDGET, RELEASE
from scripts.generalist_material import OUT
from scripts.middle_depth_budget import worker

INTRO = (
    "Work order for the Lantern and Quill print jobs. Constructed purchasing example.\n"
    "[B] Each job's sales allowance is $860. Reserve $115 for stock and $45 for finishing. "
    "The remainder is the maximum vendor quote. A quote at or below that limit is acceptable.\n"
    "[Q] Quill orders require no courier reserve.\n"
)
EDITIONS = [
    INTRO + "[L] Lantern orders require no courier reserve.\n",
    INTRO
    + "[L] For Lantern orders reserve an additional $65 for the courier before considering the vendor quote.\n",
]
QUESTIONS = [
    "What is the maximum vendor quote in dollars for Lantern? Give just the number.",
    "What is the maximum vendor quote in dollars for Quill? Give just the number.",
    "Would you accept a $675 vendor quote for Lantern? Start with ACCEPT or DECLINE, then give the maximum quote and cite the applicable job-specific clause.",
]


ORIGINAL_READERS = ("trajectory-full-12031-512", "trajectory-answer-12031-512", "base")


def run(install, output, arms):
    install = install.resolve()
    cli = install / "env/bin/loopqwen"
    (wheel,) = install.glob("*.whl")
    caps = [int(execute(["860-115-45", f"r1-{courier}"])[-1]) for courier in (0, 65)]
    if caps != [700, 635] or [675 <= c for c in caps] != [True, False]:
        raise ValueError("Reference changed")
    logs = []
    results = {}
    with (
        tempfile.TemporaryDirectory() as t,
        worker(
            "eval",
            "installed-natural-documents",
            root=OUT,
            budgets=BUDGET,
            group_budget=("installed-natural-documents", 150),
        ) as guard,
    ):
        tmp = Path(t)
        kwargs = child_lease()
        kwargs["env"].pop("PYTHONPATH", None)
        kwargs["env"]["HF_HUB_OFFLINE"] = "1"
        source = tmp / "specification.txt"
        package = Path(
            subprocess.check_output(
                [
                    cli.with_name("python"),
                    "-I",
                    "-c",
                    "import loopqwen; print(loopqwen.__file__)",
                ],
                cwd=t,
                text=True,
                **kwargs,
            ).strip()
        )
        if not package.is_relative_to(install / "env"):
            raise ValueError("Foreign wheel")

        def call(*args):
            guard(force=True)
            cmd = [
                str(cli),
                "procedure",
                "--store",
                str(tmp / "store"),
                *map(str, args),
            ]
            start = time.monotonic()
            ret = subprocess.run(
                cmd,
                capture_output=True,
                cwd=t,
                text=True,
                check=True,
                timeout=50,
                **kwargs,
            )
            logs.append({"args": cmd[4:], "process_seconds": time.monotonic() - start})
            return json.loads(ret.stdout)

        source.write_text(EDITIONS[0])
        a = call("ingest", source)
        source.write_text(EDITIONS[1])
        b = call("revise", source, "--parent", a["revision"])
        source.write_text("Another file now occupies this name. Its price is $1.")
        for arm in arms:
            generation = []
            weights = RELEASE / (arm + ".safetensors")
            options = [] if arm == "base" else ["--weights", weights.resolve()]
            identity = REVISION if arm == "base" else digest(weights)
            for i, q in enumerate(QUESTIONS):
                pair = call(
                    "compare",
                    a["revision"],
                    b["revision"],
                    q,
                    "--reader",
                    "generalist-chat",
                    "--max-tokens",
                    "384",
                    "--check-equation",
                    *options,
                )
                for ed, (r, v) in enumerate(zip(pair, (a, b), strict=True)):
                    if (
                        r["release"],
                        r["revision"],
                        r["artifact_bytes"],
                        r["source_open"],
                    ) != (identity, v["revision"], v["artifact_bytes"], True):
                        raise ValueError("Wrong reader or document edition")
                    answer = r["answer"].strip()
                    cap = caps[ed] if i != 1 else 700
                    if i < 2:
                        ok = bool(re.fullmatch(rf"\$?{cap}(?:\.0+)?", answer))
                    else:
                        action = "ACCEPT" if 675 <= cap else "DECLINE"
                        ok = bool(
                            re.match(rf"^{action}\b", answer, re.IGNORECASE)
                            and re.search(rf"(?<!\d){cap}(?!\d)", answer)
                            and "[L]" in answer
                        )
                    generation.append(
                        {
                            "fork": i,
                            "edition": ed,
                            "correct": ok and r["finished"],
                            "reply": r,
                        }
                    )
            results[arm] = {
                "requests": generation,
                "correct": sum(r["correct"] for r in generation),
                "complete": all(r["correct"] for r in generation),
            }
            print(arm, results[arm]["correct"], flush=True)
            save(
                output,
                {
                    "wheel": digest(wheel),
                    "module": str(package),
                    "dependencies": digest(install / "requirements.txt"),
                    "documents": EDITIONS,
                    "questions": QUESTIONS,
                    "artifacts": [a, b],
                    "cap_reference": caps,
                    "reader_results": results,
                    "commands": logs,
                    "scope": "One authored open demonstration. Sources are immutable. Three independent native compare processes per reader, width one, with the same reader shared across the two revisions. Decision delivery requires the action, correct cap and [L] citation.",
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=DEFAULT)
    p.add_argument(
        "--arm", help="Repeat the same six asks for one named release or base."
    )
    p.add_argument(
        "--record",
        action="store_true",
        help="Archive the named release's measured answers.",
    )
    p.add_argument(
        "--output",
        type=Path,
        help="Save new replies separately from the published measurement.",
    )
    args = p.parse_args()
    if args.arm and (Path(args.arm).name != args.arm or args.arm in (".", "..")):
        p.error("Expected a release name")
    if args.record and (not args.arm or args.output):
        p.error("--record needs one named --arm and its own archive destination")
    archived = OUT / "checked-equations/installed" / (str(args.arm) + ".json")
    target = archived if args.record else args.output or args.directory / "replay.json"
    run(args.directory, target, [args.arm] if args.arm else ORIGINAL_READERS)
