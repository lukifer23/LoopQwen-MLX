"""Replay a measured favorable and unfavorable amended rule through the installed CLI."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time
from loopqwen.io import read, save, digest
from loopqwen.v3.features import BASE
from scripts.procedure_attempts import ROOT, OUT
from scripts.procedure_fit import RELEASE


def run(binary, stepwise=False):
    panel = "self-steps" if stepwise else "evaluation"
    docs = {w["id"]: w for w in read(ROOT / f"rules-{panel}.json")}
    keys = (
        [next(k for k, v in docs.items() if v["depth"] == 3)]
        if stepwise
        else ["evaluation-20-1", "evaluation-13-2"]
    )
    output = []
    tag = "k1" if stepwise else "w2"
    adapter = (RELEASE / f"rules-{tag}.safetensors").resolve()
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)

        def invoke(*args):
            start = time.perf_counter()
            result = subprocess.run(
                [
                    binary.resolve(),
                    "procedure",
                    *args,
                    "--weights",
                    adapter,
                    "--base",
                    BASE.resolve(),
                ],
                cwd=root,
                text=True,
                capture_output=True,
            )
            if result.returncode:
                raise RuntimeError(result.stderr)
            return dict(
                process_seconds=time.perf_counter() - start, **json.loads(result.stdout)
            )

        for key in keys:
            w = docs[key]
            ref = (
                [
                    x
                    for x in read(OUT / "self-steps/k1.json")["rows"]
                    if x["world"] == key and x["mode"] == "stepwise"
                ]
                if stepwise
                else next(
                    x for x in read(OUT / "rules-eval" / "w2.json") if x["id"] == key
                )
            )
            if not stepwise:
                ref = ref["results"]
            writes = []
            answers = []
            for e, source in enumerate(w["documents"]):
                path = root / "rules.txt"
                path.write_text(source)
                artifact = root / f"{key}-{e}.safetensors"
                proof = invoke(
                    "write-state", artifact, path, "--depth", "1" if stepwise else "2"
                )
                writes.append(proof)
                path.unlink()
                for q, question in enumerate(w["questions"]):
                    response = invoke(
                        "read-state",
                        artifact,
                        question,
                        "--depth",
                        "1",
                        "--expected-sha",
                        proof["revision"],
                        *(["--stepwise-signals"] if stepwise else []),
                    )
                    recorded = next(
                        x for x in ref if x["edition"] == e and x["query"] == q
                    )
                    if response["ids"] != recorded["ids"]:
                        raise ValueError((key, e, q, response["ids"], recorded["ids"]))
                    if stepwise and [s["ids"] for s in response["steps"]] != [
                        s["ids"] for s in recorded["steps"]
                    ]:
                        raise ValueError("generated intermediate path differs")
                    answers.append(
                        dict(edition=e, question=q, gold=w["answers"][e][q], **response)
                    )
            output.append(
                dict(
                    id=key,
                    documents=w["documents"],
                    questions=w["questions"],
                    writes=writes,
                    answers=answers,
                )
            )
    name = "installed-self-steps.json" if stepwise else "installed-rules.json"
    save(OUT / name, dict(adapter=digest(adapter), worlds=output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("--stepwise", action="store_true")
    args = parser.parse_args()
    run(args.binary, args.stepwise)
