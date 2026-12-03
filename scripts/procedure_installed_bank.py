"""Adversarially exercise the installed writer and consumer in separate working directories."""

import argparse
import json
import random
import subprocess
import tempfile
import time
from pathlib import Path
from loopqwen.io import read, save, digest
from scripts.procedure_attempts import ROOT, OUT
from scripts.procedure_fit import RELEASE
from loopqwen.v3.features import BASE


def run(binary):
    binary = Path(binary).resolve()
    f = next(
        x for x in read(ROOT / "development.json") if x["id"] == "development-single-30"
    )
    common = [
        "--weights",
        str((RELEASE / "bank-paired.safetensors").resolve()),
        "--base",
        str(BASE.resolve()),
    ]

    def invoke(args, cwd, expected=True):
        start = time.monotonic()
        p = subprocess.run(
            [binary, "procedure", *args, *common],
            cwd=cwd,
            capture_output=True,
            text=True,
        )
        if expected:
            if p.returncode:
                raise RuntimeError(p.stderr)
            return dict(
                output=json.loads(p.stdout), process_seconds=time.monotonic() - start
            )
        if p.returncode == 0:
            raise ValueError("stale revision accepted")
        return dict(returncode=p.returncode, reason=p.stderr.splitlines()[-1])

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        producer = root / "producer"
        consumer = root / "consumer"
        producer.mkdir()
        consumer.mkdir()
        path = producer / "handbook.txt"
        same = consumer / path.name
        same.write_text("Unrelated document with a different answer.\n")
        banks = []
        writes = []
        for e, doc in enumerate(f["documents"]):
            path.write_text(doc)
            bank = consumer / (
                random.Random(f"installed-file-{e}").randbytes(12).hex()
                + ".safetensors"
            )
            write = invoke(["write-bank", str(bank), str(path)], producer)
            writes.append(write)
            banks.append(bank)
        path.unlink()
        # The source files, writer process and private producer directory are absent for the forks.
        producer.rmdir()
        results = []
        for e, bank in enumerate(banks):
            sha = digest(bank)
            for q, question in enumerate(f["questions"]):
                p = invoke(
                    ["read-bank", str(bank), question, "--expected-sha", sha], consumer
                )
                results.append(dict(edition=e, query=q, gold=f["answers"][e][q], **p))
        original_sha = digest(banks[0])
        same.write_text("Another unrelated file; the evidence basename is unchanged.\n")
        repeat = invoke(
            [
                "read-bank",
                str(banks[0]),
                f["questions"][0],
                "--expected-sha",
                original_sha,
            ],
            consumer,
        )
        if repeat["output"]["ids"] != results[0]["output"]["ids"]:
            raise ValueError("unrelated file influenced output")
        stale = invoke(
            [
                "read-bank",
                str(banks[1]),
                f["questions"][0],
                "--expected-sha",
                original_sha,
            ],
            consumer,
            False,
        )
        save(
            OUT / "installed-bank.json",
            dict(
                binary_sha=digest(binary),
                world=f["id"],
                writes=writes,
                rows=results,
                repeat=repeat,
                stale=stale,
            ),
        )
        print([(r["gold"], r["output"]["text"].strip()) for r in results])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("binary", type=Path)
    run(p.parse_args().binary)
