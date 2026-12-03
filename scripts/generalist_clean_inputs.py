"""Rebuild the generalist corpora in a clean checkout using verified source bytes only."""

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_material import OUT, ROOT
from scripts.generalist_sources import verify


def run():
    repo = Path.cwd().resolve()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    manifests = read(ROOT / "upstream-inputs.json")
    with tempfile.TemporaryDirectory() as tmp:
        checkout = Path(tmp) / "checkout"
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--shared",
                "--no-checkout",
                str(repo),
                str(checkout),
            ],
            check=True,
        )

        def git(*args):
            subprocess.run(
                ["git", *args], cwd=checkout, check=True, capture_output=True
            )

        git(
            "sparse-checkout",
            "set",
            "loopqwen",
            "scripts",
            "research/diagnostics/generalist",
            "docs/measurements/middle-depth/standard-five",
        )
        git("checkout", "--detach", commit)
        for name, spec in manifests.items():
            orig = repo / name
            verify(orig, spec)
            new = checkout / name
            if new.exists():
                verify(new, spec)
            else:
                new.parent.mkdir(parents=True, exist_ok=True)
                new.symlink_to(orig)
        wb = Path("data/generalist/wildbench/wb.parquet")
        if digest(repo / wb) != read(ROOT / "field.json")["source_sha"]:
            raise ValueError(wb)
        (checkout / wb).parent.mkdir(parents=True, exist_ok=True)
        (checkout / wb).symlink_to(repo / wb)
        env = dict(os.environ, PYTHONPATH=str(checkout), HF_HUB_OFFLINE="1")
        commands = [
            ("generalist_material",),
            ("generalist_panel",),
            ("generalist_field",),
            ("generalist_retention", "build"),
            ("generalist_distill_data",),
        ]
        costs = []
        for stage, *args in commands:
            start = time.monotonic()
            proc = subprocess.run(
                [sys.executable, "-m", "scripts." + stage, *args],
                cwd=checkout,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            if proc.returncode:
                raise RuntimeError(stage + "\n" + proc.stderr[-2000:])
            costs.append(
                {
                    "module": stage,
                    "arguments": args,
                    "seconds": time.monotonic() - start,
                }
            )
            print(stage, flush=True)
        expected = {
            "training.jsonl": read(ROOT / "training.json")["sha256"],
            "distill.jsonl": read(ROOT / "distill-data.json")["sha256"],
        }
        expected.update(
            {
                s + ".json": m["sha256"]
                for s, m in read(ROOT / "panels.json")["splits"].items()
            }
        )
        for s in ("field", "retention"):
            expected[s + ".json"] = read(ROOT / (s + ".json"))["sha256"]
        for name, sha in expected.items():
            p = checkout / "data/generalist" / name
            if p.is_symlink() or digest(p) != sha:
                raise ValueError("Rebuilt corpus differs: " + name)
        dirty = subprocess.check_output(
            [
                "git",
                "diff",
                "--name-only",
                "HEAD",
                "--",
                "research/diagnostics/generalist",
            ],
            cwd=checkout,
            text=True,
        ).strip()
        if dirty:
            raise ValueError("Regenerated registration differs: " + dirty)
        save(
            OUT / "clean-inputs.json",
            {
                "commit": commit,
                "inputs": len(manifests) + 1,
                "rebuilt": expected,
                "costs": costs,
                "scope": "New sparse checkout with individually verified source files, previously enrolled standard-five requests, original field Parquet and pinned local tokenizer. No generated generalist cohort, student release or optimizer state supplied.",
            },
        )


if __name__ == "__main__":
    run()
