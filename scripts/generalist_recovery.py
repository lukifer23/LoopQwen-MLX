"""Materialize and verify the two live optimizer generations for a released generalist."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import safe_open

from loopqwen.io import digest, read, save
from loopqwen.store import Store
from scripts.generalist_fit import RELEASE, STORE
from scripts.generalist_material import OUT


def verify(arm):
    name, horizon = arm.rsplit("-", 1)
    step = int(horizon)
    line = "generalist/" + name
    delta = RELEASE / (arm + ".safetensors")
    released = read(delta.with_suffix(".json"))
    if digest(delta) != released["sha256"]:
        raise ValueError("Portable delta differs from its manifest")
    store = Store(root=STORE)
    try:
        generations = store.generations(line)
        if len(generations) != 2 or generations[0]["step"] != step:
            raise ValueError(
                "The requested release must match the latest live optimizer"
            )
        results = []
        for g in generations:
            with TemporaryDirectory() as tmp:
                p = Path(tmp) / "verified"
                store.materialize(g["manifest"], p)
                hashes = {f.name: digest(f) for f in p.iterdir()}
                if hashes != store.read_manifest(g["manifest"])["files"]:
                    raise ValueError("Generation content differs")
                state = read(p / "state.json")
                with safe_open(p / "optimizer.safetensors", framework="np") as opt:
                    actual = int(opt.get_tensor("step").item())
                # The initial supervised fit processes batches of two examples.
                cursor = state.get("examples", state.get("updates"))
                if cursor != g["step"] or actual != (
                    cursor // 2 if arm.startswith("seed-") else cursor
                ):
                    raise ValueError((cursor, actual, g["step"]))
                results.append(
                    {
                        "step": cursor,
                        "optimizer_step": actual,
                        "manifest": g["manifest"],
                        "files": hashes,
                    }
                )
        if results[0]["files"]["adapter.safetensors"] != released["sha256"]:
            raise ValueError("Latest optimizer and inference adapter disagree")
    finally:
        store.close()
    result = {"lineage": line, "release": released["sha256"], "generations": results}
    save(OUT / "verified-resume" / (arm + ".json"), result)
    print(arm, [(r["step"], r["optimizer_step"]) for r in results])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    verify(p.parse_args().arm)
