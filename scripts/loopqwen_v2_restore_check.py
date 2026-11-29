"""Reconstruct a fitted K2 bundle in a fresh directory and verify every exported byte."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from loopqwen.io import read, save
from scripts.loopqwen_v2_common import REPORT, RUN
from scripts.loopqwen_v2_export import DEST, export
from scripts.loopqwen_v2_retain import ARCHIVE, restore


def verify(branch):
    tag = "dev" if branch == "screen" else branch
    fit = read(REPORT / (branch + "-fit.json"))
    expected = read(REPORT / "exports" / (tag + "-k2.json"))
    DEST.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DEST) as tmp:
        root = Path(tmp)
        state = root / "resume"
        restore(branch, state)
        checkpoint = state / Path(fit["checkpoint"]).relative_to(RUN)
        manifest = export(checkpoint, root / "standalone", 2)
        if manifest != expected:
            raise ValueError("Reconstructed export differs from the original")
    proof = dict(
        matches=True,
        files=len(manifest["files"]),
        archived_state=manifest["state"],
        archive=read(ARCHIVE / (branch + ".json"))["archive"],
        weight=manifest["files"]["v2.safetensors"],
    )
    save(REPORT / "exports" / (branch + "-restore-check.json"), proof)
    print(proof, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch", choices=("screen", "correction"))
    verify(parser.parse_args().branch)
