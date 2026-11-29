"""Run one completed fixed screen in separate non-overlapping native model processes."""

import argparse
from pathlib import Path
import subprocess
import sys

from loopqwen.io import read, save, digest
from scripts.loopqwen_v2_common import REPORT, MODELS
from scripts.loopqwen_v2_export import DEST, export


def command(module, *args):
    subprocess.run(
        [sys.executable, "-m", "scripts.loopqwen_v2_" + module, *map(str, args)],
        check=True,
    )


def evaluate(branch, split):
    fit = read(REPORT / (branch + "-fit.json"))
    if not fit["completed"]:
        raise ValueError("The fixed fit must finish first")
    if branch == "screen":
        assert fit["positions"] == 590073 and fit["steps"] == 986 and split == "dev"
    elif branch == "correction":
        if (
            split != "correction"
            or read(REPORT / "dev/base-k2/decision.json")["passed"]
        ):
            raise ValueError("Correction requires its registered first-screen miss")
    else:
        raise ValueError(branch)
    checkpoint = Path(fit["checkpoint"])
    assert digest(checkpoint / "state.json") == fit["state"]["state"]
    for k in (1, 2):
        manifest = export(checkpoint, DEST / f"{branch}-k{k}", k)
        save(REPORT / "exports" / f"{split}-k{k}.json", manifest)
    command("retain", "retain", branch)
    command("audit", DEST / f"{branch}-k2", branch)
    # Product first. K1 is exclusively a diagnostic on the same fitted state.
    command("evaluate", split, "base")
    command("evaluate", split, "k2", "--bundle", DEST / f"{branch}-k2")
    command("evaluate", split, "k1", "--bundle", DEST / f"{branch}-k1")
    command("grade", split, "base", "k2")
    command("grade", split, "k1", "k2")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("branch", choices=("screen", "correction"))
    a = p.parse_args()
    evaluate(a.branch, "dev" if a.branch == "screen" else a.branch)
