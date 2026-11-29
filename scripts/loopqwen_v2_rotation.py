"""Keep the newest two verified optimizer generations in each v2 fitting lineage."""

import argparse
import re
import shutil
from pathlib import Path

from loopqwen.io import digest, read, save


def rotate(folder, apply=False):
    pointer = read(folder / "latest.json")
    names = [n for n in (pointer["path"], pointer["previous"]) if n]
    if any(not re.fullmatch(r"step-\d{4,}", n) for n in names):
        raise ValueError("Invalid restart pointer")
    paths = [folder / n for n in names]
    for p in paths:
        if p.is_symlink() or not p.is_dir():
            raise ValueError(p)
    current = read(paths[0] / "state.json")
    if digest(paths[0] / "state.json") != pointer["state"]:
        raise ValueError("Latest state differs")
    exact = {"adapters.safetensors", "optimizer.safetensors", "registration.json"}
    for p in paths:
        state = read(p / "state.json")
        if set(state["hashes"]) != exact or state["identity"] != current["identity"]:
            raise ValueError("Recovery identity differs")
        if any(digest(p / n) != sha for n, sha in state["hashes"].items()):
            raise ValueError("Recovery tensors differ")
    removed = []
    for p in sorted(folder.glob("step-*")):
        if p in paths or p.is_symlink() or not re.fullmatch(r"step-\d{4,}", p.name):
            continue
        if int(p.name[5:]) >= min(int(n[5:]) for n in names):
            continue
        members = list(p.iterdir())
        if {f.name for f in members} != exact | {"state.json"} or any(
            f.is_symlink() or not f.is_file() for f in members
        ):
            continue
        state = read(p / "state.json")
        if state["identity"] != current["identity"] or state["step"] != int(p.name[5:]):
            continue
        record = {
            "name": p.name,
            "state": digest(p / "state.json"),
            "bytes": sum(f.stat().st_size for f in members),
        }
        removed.append(record)
        if apply:
            shutil.rmtree(p)
    return {
        "kept": names,
        "generations": removed,
        "bytes": sum(r["bytes"] for r in removed),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    from scripts.loopqwen_v2_common import REPORT, RUN

    receipts = {}
    for branch in ("screen", "correction"):
        fit = read(REPORT / (branch + "-fit.json"))
        folder = Path(fit["checkpoint"]).parent
        if not folder.resolve().is_relative_to(RUN.resolve()):
            raise ValueError(folder)
        verified = read(REPORT / "exports" / (branch + "-restore-check.json"))
        if (
            not verified["matches"]
            or verified["archived_state"] != fit["state"]["state"]
        ):
            raise ValueError("Rebuild and verify the cold archive first")
        receipts[branch] = rotate(folder, args.apply)
    if args.apply and any(r["generations"] for r in receipts.values()):
        save(REPORT / "checkpoint-rotation.json", receipts)
    print(
        {b: (len(r["generations"]), r["bytes"], r["kept"]) for b, r in receipts.items()}
    )
