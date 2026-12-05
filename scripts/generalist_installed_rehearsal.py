"""Replay a selected rescue and a selected spoil through independently installed CLI processes."""

import argparse
import json
import subprocess
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

from loopqwen.io import digest, read, save
from loopqwen.worker import child_lease
from scripts.generalist_anchor_campaign import PROGRAM
from scripts.generalist_anchor_data import ACTORS, FOLDER
from scripts.generalist_audio_work_order import FOLDER as AUDIO
from scripts.generalist_audio_work_order import INSTALL
from scripts.generalist_calculator_data import PANEL, PIN
from scripts.generalist_calculator_results import FOLDER as FINANCE
from scripts.generalist_calculator_results import correct
from scripts.generalist_filing_fit import ARMS as FILING_ARMS
from scripts.generalist_filing_fit import EVAL_LIMIT
from scripts.generalist_filing_fit import FOLDER as FILING_RESULTS
from scripts.generalist_fit import BUDGET, RELEASE
from scripts.generalist_material import OUT
from scripts.middle_depth_budget import worker


def run(arm, cli, remaining=False, contract=False):
    larger = arm == "strong-q4"
    if larger and not contract:
        raise ValueError("The 4B installed demo uses the explicit calculator protocol")
    full_filing = arm in FILING_ARMS
    output = FILING_RESULTS if full_filing else FOLDER
    install = AUDIO / "install.json"
    budget = EVAL_LIMIT if full_filing else ("generalist-rehearsal-demo", 90)
    suffix = ""
    flags = ["--calculator"]
    if full_filing and remaining:
        raise ValueError(
            "The full-filing demo uses the two named expanded-file examples"
        )
    if digest(PANEL) != read(PIN)["evaluation"]:
        raise ValueError("Different exhibit sources")
    selected = {"EOG", "NKE"} if full_filing else {"ORLY", "RE"}
    if contract:
        from scripts import generalist_publisher_contract as study

        if remaining or arm not in (ACTORS[0], "strong-q4"):
            raise ValueError("Unexpected installed direct-contract reader")
        if digest(study.PUBLIC) != read(study.PIN)["sha256"]:
            raise ValueError("Different installed contract cohort")
        selected = {read(study.PUBLIC)[0]["group"]}
        output = OUT / study.SPLIT
        install = output / "install.json"
        budget = study.LIMIT
        suffix = read(study.PIN)["suffix"]
        flags = ["--describe-calculator", "--direct-answer"]
    if remaining:
        old, new = (
            read(FINANCE / "exhibits" / (a + ".json"))["complete"]
            for a in (PROGRAM, ACTORS[0])
        )
        if old.keys() != new.keys():
            raise ValueError("Different company cohorts")
        selected = {key for key in old if old[key] != new[key]} - selected
    cases = {w["company"]: w for w in read(PANEL)["worlds"] if w["company"] in selected}
    if cases.keys() != selected or not selected:
        raise ValueError("Selected demonstration sources unavailable")
    cli = cli.resolve()
    (wheel,) = cli.parents[2].glob("*.whl")
    restore = nullcontext()
    if larger:
        from scripts.generalist_judge import judge_weights

        restore = judge_weights()
        sha = read(Path("docs/measurements/procedure/strong-storage.json"))["upstream"][
            "sha256"
        ]
        weight_flags = [
            "--instruct-4b",
            Path("data/research_external/cross-view-teacher").resolve(),
        ]
    else:
        weights = (RELEASE / (arm.removesuffix("-q8") + ".safetensors")).resolve()
        sha = digest(weights)
        if sha != read(weights.with_suffix(".json"))["sha256"]:
            raise ValueError("Changed adapter")
        weight_flags = ["--weights", weights]
    if digest(wheel) != read(install)["wheel"]:
        raise ValueError("Different installed reader or release")
    prompts = {}
    extra = {}
    if contract:
        cohort = {r["id"]: r["prompt"] for r in read(study.PUBLIC)}
        for world in cases.values():
            for f in world["forks"]:
                if (
                    f["prompt"] + suffix
                    != cohort[f"{world['id']}/{f['edition']}/{f['query']}"]
                ):
                    raise ValueError("Installed public text differs from the batch")
        scored = output / "result.json"
        batch = {r["id"]: r["answer"] for r in read(scored)["arms"][arm]["records"]}
        extra = {"contract": digest(study.PIN), "reference_batch": digest(scored)}
    elif full_filing:
        from scripts.generalist_report_context import FOLDER as CONTEXT
        from scripts.generalist_report_context import PIN as CONTEXT_PIN
        from scripts.generalist_report_context import PUBLIC

        if read(CONTEXT_PIN)["sha256"] != digest(PUBLIC):
            raise ValueError("Different full filing evidence")
        prompts = {r["id"]: r["prompt"] for r in read(PUBLIC)}
        scored = CONTEXT / (arm + ".json")
        batch = {r["id"]: r["action"]["answer"] for r in read(scored)["answers"]}
        extra = {"expanded_inputs": digest(PUBLIC), "reference_batch": digest(scored)}
    else:
        batch = {
            r["id"]: r["delivery"]["answer"]
            for r in read(FINANCE / "exhibits" / (arm + ".json"))["rows"]
        }
    results = {}
    with (
        worker(
            "eval",
            "installed-rehearsal-" + arm,
            root=OUT,
            budgets=BUDGET,
            group_budget=budget,
            additional_budget=("generalist-installed-full-filings", 75)
            if full_filing
            else None,
        ) as guard,
        restore,
        tempfile.TemporaryDirectory() as tmp,
    ):
        root = Path(tmp)
        leased = child_lease()
        leased["env"].pop("PYTHONPATH", None)
        leased["env"]["HF_HUB_OFFLINE"] = "1"
        package = subprocess.check_output(
            [
                cli.with_name("python"),
                "-I",
                "-c",
                "import loopqwen;print(loopqwen.__file__)",
            ],
            cwd=root,
            text=True,
            **leased,
        ).strip()
        if not Path(package).is_relative_to(cli.parents[1]):
            raise ValueError("Reader was not imported from the installation")
        for company, world in cases.items():
            commands = []

            def call(*args, store=root / company, history=commands):
                begin = time.monotonic()
                invocation = [cli, "procedure", "--store", store, *args]
                proc = subprocess.run(
                    invocation,
                    cwd=root,
                    capture_output=True,
                    check=True,
                    text=True,
                    timeout=60,
                    **leased,
                )
                history.append(
                    {
                        "argv": list(map(str, invocation)),
                        "seconds": time.monotonic() - begin,
                    }
                )
                guard()
                return json.loads(proc.stdout)

            forks = world["forks"]
            rendered = [
                prompts[f"{world['id']}/{f['edition']}/{f['query']}"]
                if full_filing
                else f["prompt"]
                for f in forks
            ]
            documents = [rendered[i].rsplit("\n\n", 1)[0] for i in (0, 2)]
            if any(
                rendered[i + 1].rsplit("\n\n", 1)[0] != doc
                for i, doc in zip((0, 2), documents, strict=True)
            ):
                raise ValueError("Later questions do not share evidence bytes")
            source = root / "filing.txt"
            source.write_text(documents[0])
            old = call("ingest", source)
            source.write_text(documents[1])
            new = call("revise", source, "--parent", old["revision"])
            source.write_text("An unrelated filing now occupies this filename.")
            answers = []
            for q in (0, 1):
                question = rendered[q].rsplit("\n\n", 1)[1] + suffix
                pair = call(
                    "compare",
                    old["revision"],
                    new["revision"],
                    question,
                    "--reader",
                    "generalist-chat",
                    *flags,
                    *weight_flags,
                    "--max-tokens",
                    "192",
                )
                for edition, (record, stamp) in enumerate(
                    zip(pair, (old, new), strict=True)
                ):
                    f = forks[2 * edition + q]
                    if (
                        record["release"],
                        record["revision"],
                        record["artifact_bytes"],
                    ) != (sha, stamp["revision"], stamp["artifact_bytes"]):
                        raise ValueError(
                            "Versioned reply differs from installed release"
                        )
                    key = f"{world['id']}/{edition}/{q}"
                    answers.append(
                        {
                            "id": key,
                            "gold": f["gold"],
                            "correct": bool(
                                record["finished"]
                                and correct(record["answer"], f["gold"], not q)
                            ),
                            "batch_answer": batch[key],
                            "reply": record,
                        }
                    )
            results[company] = {
                "commands": commands,
                "versions": [old, new],
                "answers": answers,
                "complete": all(r["correct"] for r in answers),
            }
    save(
        output
        / ("installed-other-switches" if remaining else "installed")
        / (arm + ".json"),
        {
            "scope": (
                "First enrolled FinQA company on the shared explicit calculator contract."
                if contract
                else "All remaining disagreements on open-panel company completion."
                if remaining
                else "Two deliberately selected company examples from the open panel."
            ),
            "sources": digest(PANEL),
            **extra,
            "wheel": digest(wheel),
            "package": package,
            "release": sha,
            "results": results,
        },
    )
    print(
        arm,
        {k: [r["reply"]["answer"] for r in v["answers"]] for k, v in results.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=(PROGRAM, ACTORS[0], *FILING_ARMS, "strong-q4"))
    p.add_argument("--cli", type=Path, default=INSTALL)
    p.add_argument("--remaining-switches", action="store_true")
    p.add_argument("--calculator-contract", action="store_true")
    args = p.parse_args()
    run(args.arm, args.cli, args.remaining_switches, args.calculator_contract)
