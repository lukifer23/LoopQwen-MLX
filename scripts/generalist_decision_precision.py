"""Recompute the training-target divergence using portable deltas at training precision."""

from pathlib import Path

import mlx.core as mx

from loopqwen.io import digest, read, save
from scripts.generalist_decision_fit import soft_loss
from scripts.generalist_decision_results import HARD
from scripts.generalist_decision_teacher import (
    ARMS,
    EVAL,
    FOLDER,
    SEEDS,
    checked,
    key,
    schedule,
)
from scripts.generalist_evaluate import load_arm
from scripts.generalist_fit import BUDGET
from scripts.generalist_material import OUT, ROOT
from scripts.middle_depth_budget import worker


def main():
    checked()
    prompts = {key(r): r["compact"] for r in read(schedule(SEEDS[0]))}
    ref = FOLDER / "teacher.json"
    targets = []
    for f, sha in read(ref)["packs"].items():
        if digest(Path(f)) != sha:
            raise ValueError(f)
        targets.extend(r for r in read(f)["rows"] if r["accepted"])
    for arm in (HARD[0], ARMS[0], HARD[1], ARMS[1]):
        path = FOLDER / "precision" / (arm + ".json")
        q8 = read(FOLDER / "fidelity" / (arm + ".json"))
        proof = {
            "design": digest(ROOT / "decision-precision.md"),
            "teacher": digest(ref),
            "weights": q8["identity"]["model"],
        }
        if path.exists():
            if read(path)["identity"] != proof:
                raise ValueError(path)
            continue
        with worker(
            "eval",
            "decision-bf16-" + arm,
            root=OUT,
            budgets=BUDGET,
            group_budget=EVAL,
            additional_budget=("decision-training-precision", 60),
        ) as guard:
            model, _, identity, bits, _ = load_arm(arm.removesuffix("-q8") + "-bf16")
            if bits is not None or identity != proof["weights"]:
                raise ValueError(arm)
            results = []
            for i, r in enumerate(targets):
                if i % 8 == 0:
                    guard()
                p = prompts[r["key"]]
                kl = float(
                    soft_loss(
                        model,
                        mx.array([p + r["tokens"][:-1]]),
                        mx.array([len(p) - 1 + j for j in r["positions"]]),
                        mx.array(r["top"]),
                        mx.array(r["mass"], dtype=mx.float32),
                    )
                )
                results.append(
                    {"key": r["key"], "positions": len(r["positions"]), "kl": kl}
                )
            n = sum(r["positions"] for r in results)
            if n != 2407:
                raise ValueError("Different supervised positions")
            save(
                path,
                {
                    "identity": proof,
                    "rows": results,
                    "positions": n,
                    "bf16": sum(r["positions"] * r["kl"] for r in results) / n,
                    "int8": q8["families"]["all"]["mean_kl"],
                },
            )
            del model
            mx.clear_cache()


if __name__ == "__main__":
    main()
