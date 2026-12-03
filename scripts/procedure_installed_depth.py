"""Compare four installed, process-isolated hybrid schedules with the enrolled model."""

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

from loopqwen.io import digest, read, save
from loopqwen.v3.features import BASE
from scripts.procedure_attempts import ROOT, OUT
from scripts.procedure_fit import RELEASE


def check(binary):
    binary = binary.resolve()
    weights = (RELEASE / "recurrent-192.safetensors").resolve()
    world = next(
        w for w in read(ROOT / "development.json") if w["id"] == "development-single-30"
    )
    records = read(OUT / "predictions" / "recurrent-192" / (world["id"] + ".json"))[
        "results"
    ]
    enrolled = {
        (r["w"], r["r"], r["question"]): r["ids"] for r in records if r["edition"] == 0
    }
    starts, forks = [], []

    def invoke(args, directory):
        begin = time.perf_counter()
        p = subprocess.run(
            [
                binary,
                "procedure",
                *args,
                "--weights",
                weights,
                "--base",
                BASE.resolve(),
            ],
            cwd=directory,
            capture_output=True,
            text=True,
        )
        if p.returncode:
            raise RuntimeError(p.stderr)
        return dict(process_seconds=time.perf_counter() - begin, **json.loads(p.stdout))

    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        for w in (1, 2):
            doc = root / "directions.txt"
            doc.write_text(world["documents"][0])
            state = root / f"w{w}.safetensors"
            starts.append(invoke(["write-state", state, doc, "--depth", str(w)], root))
            doc.unlink()
            identity = digest(state)
            for r in (1, 2):
                for q, query in enumerate(world["questions"]):
                    output = invoke(
                        [
                            "read-state",
                            state,
                            query,
                            "--depth",
                            str(r),
                            "--expected-sha",
                            identity,
                        ],
                        root,
                    )
                    if output["ids"] != enrolled[w, r, q] or digest(state) != identity:
                        raise ValueError((w, r, q, output["ids"], enrolled[w, r, q]))
                    forks.append(dict(question=q, **output))
    save(
        OUT / "installed-depth.json",
        dict(world=world["id"], adapter=digest(weights), writes=starts, forks=forks),
    )
    print(
        f"{len(forks)} restored fork outputs matched all enrolled generated token IDs"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    check(parser.parse_args().binary)
