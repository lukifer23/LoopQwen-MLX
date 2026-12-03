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


def run(binary):
    docs = {w["id"]: w for w in read(ROOT / "rules-evaluation.json")}
    output = []
    adapter = (RELEASE / "rules-w2.safetensors").resolve()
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

        for key in ("evaluation-20-1", "evaluation-13-2"):
            w = docs[key]
            ref = next(
                x for x in read(OUT / "rules-eval" / "w2.json") if x["id"] == key
            )
            writes = []
            answers = []
            for e, source in enumerate(w["documents"]):
                path = root / "rules.txt"
                path.write_text(source)
                artifact = root / f"{key}-{e}.safetensors"
                proof = invoke("write-state", artifact, path, "--depth", "2")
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
                    )
                    recorded = next(
                        x
                        for x in ref["results"]
                        if x["edition"] == e and x["query"] == q
                    )
                    if response["ids"] != recorded["ids"]:
                        raise ValueError((key, e, q, response["ids"], recorded["ids"]))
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
    save(OUT / "installed-rules.json", dict(adapter=digest(adapter), worlds=output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    run(parser.parse_args().binary)
