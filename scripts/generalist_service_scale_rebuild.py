"""Recover every source, supervised token and training order off-line in a new checkout."""

import subprocess
import time
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_rehearsal_rebuild import scoring_tree
from scripts.generalist_service_scale_data import PIN as DATA_PIN
from scripts.generalist_service_scale_data import TRAIN
from scripts.generalist_service_scale_fit import FOLDER, PIN, PRIOR, SOURCE


def main():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    cache = DATA / "remaining-linked-school.json"
    sources = [Path(k) for k in read(DATA_PIN)["source_files"] if Path(k) != cache]
    calc = DATA / "calculator-learning.jsonl"
    if calc not in sources:
        sources.append(calc)
    archived = [
        Path("scripts"),
        Path("loopqwen"),
        Path("experiments"),
        Path("research/experiments"),
        ROOT,
        SOURCE,
        SOURCE.with_suffix(".json"),
        OUT / "school-programs/training.json",
        *sorted((PRIOR / "fit").glob("operand-hard-62213-*.json")),
    ]
    start = time.monotonic()
    with scoring_tree(commit, archived, sources) as (checkout, run):
        run("school_programs", "--remaining")
        run("service_scale_data")
        run("service_scale_fit", "enroll")
        checked = (cache, OUT / "school-programs/remaining.json", TRAIN, DATA_PIN, PIN)
        for p in checked:
            if digest(checkout / p) != digest(p):
                raise ValueError(p)
    save(
        FOLDER / "clean-inputs.json",
        {
            "commit": commit,
            "sources": {str(p): digest(p) for p in sources},
            "rebuilt": {str(p): digest(p) for p in checked},
            "seconds": time.monotonic() - start,
            "scope": "Fresh source archive. Supplied the archived tokenizer and upstream case files locally. Rebuilt connected calculations, all 6144 pairs of response targets and both order hashes from the actual source data.",
        },
    )


if __name__ == "__main__":
    main()
