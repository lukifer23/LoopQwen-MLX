"""Use only the installed CLI to ingest, amend and query three real versioned rulebooks."""

import json
import subprocess
import tempfile
import time
from pathlib import Path

from loopqwen.io import digest, read, save
from loopqwen.worker import child_lease
from scripts.generalist_fit import BUDGET, RELEASE
from scripts.generalist_material import OUT
from scripts.generalist_procedure_transfer import COHORT, FOLDER, PARENT, TRANSFER
from scripts.middle_depth_budget import worker


def run():
    cli = Path("outputs/generalist-demo-env-procedure/bin/loopqwen").resolve()
    wheel = Path("outputs/generalist-wheel-procedure/loopqwen-0.1.0-py3-none-any.whl")
    worlds = read(COHORT)["worlds"]
    original = worlds[0]
    data = read(FOLDER / "rules" / (TRANSFER + "-q8") / "0000.json")["rows"]
    failure = next(
        w
        for w in worlds[:8]
        if w["depth"] > 1
        and any(r["world"] == w["id"] and not r["correct"] for r in data)
    )
    doc = (
        "This workshop defines its own signals. Each signal changes the current station. The latest rule for a signal supersedes its previous rule.\n"
        "On marlow: C becomes A; A becomes B; B becomes C.\nOn selden: A becomes C; C becomes B; B becomes A.\n"
    )
    authored = {
        "id": "outside-generator-names",
        "documents": [doc, doc + "On marlow: C becomes B; A becomes A; B becomes C.\n"],
        "questions": [
            "Start at A. Apply marlow. Where do you finish?",
            "Start at C. Apply selden. Where do you finish?",
        ],
        "answers": [["B", "B"], ["A", "B"]],
    }
    groups = []
    with (
        worker(
            "eval",
            "generalist-installed-procedure-transfer",
            root=OUT,
            budgets=BUDGET,
            group_budget=("generalist-installed-procedure-transfer", 120),
        ) as guard,
        tempfile.TemporaryDirectory() as tmp,
    ):
        kwargs = child_lease()
        kwargs["env"].pop("PYTHONPATH", None)
        kwargs["env"]["HF_HUB_OFFLINE"] = "1"
        local = Path(tmp)
        installed = subprocess.check_output(
            [
                cli.with_name("python"),
                "-I",
                "-c",
                "import loopqwen;print(loopqwen.__file__)",
            ],
            text=True,
            cwd=tmp,
            **kwargs,
        ).strip()
        if not Path(installed).is_relative_to(cli.parent.parent):
            raise ValueError("CLI imported outside the installed environment")

        def call(*args):
            guard(force=True)
            start = time.monotonic()
            out = subprocess.run(
                [cli, "procedure", "--store", str(local / "store"), *args],
                cwd=tmp,
                text=True,
                capture_output=True,
                check=False,
                **kwargs,
                timeout=60,
            )
            if out.returncode:
                raise RuntimeError(out.stderr)
            return json.loads(out.stdout), time.monotonic() - start

        for w in (original, authored, failure):
            file = local / "workshop.txt"
            file.write_text(w["documents"][0])
            v0, t0 = call("ingest", file)
            file.write_text(w["documents"][1])
            v1, t1 = call("revise", file, "--parent", v0["revision"])
            file.write_text("Unrelated content under the original basename.")
            results = []
            for q, question in enumerate(w["questions"]):
                args = ("compare", v0["revision"], v1["revision"], question)
                ref, _ = call(*args)
                gold = [ref[e]["result"]["value"] for e in (0, 1)]
                if gold != [w["answers"][e][q] for e in (0, 1)]:
                    raise ValueError("Independent executable disagrees")
                for name in (PARENT, TRANSFER) if w is original else (TRANSFER,):
                    release = (RELEASE / (name + ".safetensors")).resolve()
                    predicted, seconds = call(
                        *args, "--reader", "generalist", "--weights", str(release)
                    )
                    if any(
                        r["release"] != digest(release)
                        or r["revision"] != v["revision"]
                        for r, v in zip(predicted, (v0, v1), strict=True)
                    ):
                        raise ValueError("Installed model or edition differs")
                    results.append(
                        {
                            "reader": name,
                            "question": question,
                            "gold": gold,
                            "deliveries": predicted,
                            "process_seconds": seconds,
                            "correct_pair": all(
                                p["result"] and p["result"]["value"] == g
                                for p, g in zip(predicted, gold, strict=True)
                            ),
                        }
                    )
            groups.append(
                {
                    "id": w["id"],
                    "documents": w["documents"],
                    "versions": [v0, v1],
                    "ingest_process_seconds": [t0, t1],
                    "forks": results,
                }
            )
    save(
        FOLDER / "installed.json",
        {
            "wheel": digest(wheel),
            "dependencies": digest(wheel.with_name("requirements.txt")),
            "installed": installed,
            "cases": groups,
            "scope": "First enrolled source, authored nonce names outside the generator, and the first longer failure in the first measured batch. Fresh consumer processes, source-open replay of verified immutable editions, six generated tokens at batch one.",
        },
    )
    print(
        [
            (g["id"], [(r["reader"], r["correct_pair"]) for r in g["forks"]])
            for g in groups
        ]
    )


if __name__ == "__main__":
    run()
