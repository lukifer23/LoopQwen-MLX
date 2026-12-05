"""Verify or restore just the immutable inputs used by the generalist fits and tests."""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen

from loopqwen.io import digest, read
from scripts.generalist_material import ROOT


def verify(path, meta):
    if ("bytes" in meta and path.stat().st_size != meta["bytes"]) or digest(
        path
    ) != meta["sha256"]:
        raise ValueError(
            f"Source differs from the registered length or SHA-256: {path}"
        )


def fetch(path, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staging = Path(tmp) / "download"
        with urlopen(meta["source"], timeout=90) as response, staging.open("xb") as out:
            shutil.copyfileobj(response, out, length=2**20)
        verify(staging, meta)
        if path.exists():
            verify(path, meta)
        else:
            staging.replace(path)


def run(restore, calculator=False, technical=False):
    sources = read(ROOT / "upstream-inputs.json")
    dialogue = read(ROOT / "trajectory-dialogue-source.json")
    sources[dialogue["local"]] = dialogue
    if calculator:
        from scripts.shared_query_material import RAW

        url, sha = RAW["finqa/train.json"]
        sources["data/research_external/finqa/train.json"] = {
            "source": url,
            "sha256": sha,
            "bytes": 78216616,
        }
        sources["data/research_external/tatqa/tatqa_dataset_dev.json"] = {
            "source": "https://raw.githubusercontent.com/NExTplusplus/TAT-QA/870accc41953dcde885aabeb963d94aabdc0fbc3/dataset_raw/tatqa_dataset_dev.json",
            "sha256": read(ROOT / "exhibit-alignment-transfer.json")["source"],
            "bytes": 1637431,
        }
    if technical:
        registry = read(ROOT / "technical-rehearsal.json")["sources"]
        for name, chapter in registry.items():
            sources["data/research_external/distillation-prose/" + name] = {
                "source": chapter["url"],
                "sha256": chapter["sha256"],
            }
    # Recreate published upstream files before invoking the pinned choice-task harness.
    for name, m in sources.items():
        p = Path(name)
        if m["source"] and restore and not p.exists():
            fetch(p, m)
    req = Path("data/standard-five/requests.json")
    if restore and not req.exists():
        py = Path("data/standard-five/env/bin/python")
        if not py.is_file():
            raise SystemExit(
                "Create the pinned standard-five environment using docs/GENERALIST.md."
            )
        subprocess.run(
            [str(py), "-m", "scripts.middle_depth_bench_sources", "freeze"], check=True
        )
    for name, m in sources.items():
        verify(Path(name), m)
    print(
        f"Verified {len(sources)} registered inputs, {sum(Path(name).stat().st_size for name in sources):,} bytes."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--restore",
        action="store_true",
        help="Download missing source files and regenerate the choice requests",
    )
    parser.add_argument(
        "--calculator",
        action="store_true",
        help="Include the FinQA training exhibits and TAT-QA transfer source",
    )
    parser.add_argument(
        "--technical",
        action="store_true",
        help="Include the five pinned CPython rehearsal chapters",
    )
    args = parser.parse_args()
    run(args.restore, args.calculator, args.technical)
