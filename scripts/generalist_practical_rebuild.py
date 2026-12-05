"""Regenerate all four practical publisher comparisons without weights or previous scores."""

import subprocess
import time
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts import generalist_publisher_contract as contract
from scripts import generalist_publisher_prompt_cross as crossing
from scripts.generalist_publisher_service import (
    DATA,
    OUT,
    PANEL,
    ROOT,
    SCALAR,
    SPLIT,
    TRANSFER,
)
from scripts.generalist_rehearsal_rebuild import scoring_tree


def main():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    inputs = {
        Path("loopqwen"),
        Path("scripts"),
        Path("experiments"),
        Path("research/experiments"),
        ROOT,
        TRANSFER,
    }
    cohorts = [DATA / (split + ".json") for split in (SPLIT, SCALAR, contract.SPLIT)]
    cohorts.append(PANEL)
    comparisons = [
        (OUT / SPLIT / "result.json", "publisher_service", ["report"]),
        (OUT / SCALAR / "result.json", "publisher_service", ["report", "--scalar"]),
        (crossing.FOLDER / "result.json", "publisher_prompt_cross", ["report"]),
        (OUT / contract.SPLIT / "result.json", "publisher_contract", ["report"]),
    ]
    expected = {}
    batch_paths = set()
    for path, _, _ in comparisons:
        record = read(path)
        conditions = record.get("arms", record.get("conditions"))
        for v in conditions.values():
            for name, sha in v["batches"].items():
                src = Path(name)
                if digest(src) != sha:
                    raise ValueError(src)
                batch_paths.add(src)
        expected[path] = record
    inputs.update(batch_paths)

    def fixed(value):
        if isinstance(value, dict):
            return {
                k: fixed(v) for k, v in value.items() if k != "cpu_delivery_seconds"
            }
        if isinstance(value, list):
            return [fixed(v) for v in value]
        return value

    started = time.monotonic()
    with scoring_tree(commit, sorted(inputs), cohorts) as (checkout, run):
        for path, script, args in comparisons:
            run(script, *args)
            if fixed(read(checkout / path)) != fixed(expected[path]):
                raise ValueError("Practical score or native cost differs: " + str(path))
    save(
        OUT / contract.SPLIT / "clean.json",
        {
            "commit": commit,
            "supplied": {str(p): digest(p) for p in cohorts},
            "checked": {str(p): digest(p) for p in expected},
            "distinct_batches": len(batch_paths),
            "distinct_answers": sum(len(read(p)["rows"]) for p in batch_paths),
            "elapsed": time.monotonic() - started,
            "scope": "Git archive of scoring source, frozen inputs and raw predictions. Regenerated each delivered answer, extraction sensitivity, complete group, paired comparison and native timing. CPU delivery timed independently.",
        },
    )


if __name__ == "__main__":
    main()
