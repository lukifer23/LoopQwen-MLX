"""Independent fitting order, future queries, and source-level evaluation of learned rules."""

import argparse
import tempfile
from pathlib import Path
from shutil import copyfile
from loopqwen.io import read, save, digest
from loopqwen.store import Store
from loopqwen.data.rulebook import world
from loopqwen.v3.features import Frozen
from scripts.procedure_attempts import ROOT, OUT, BUDGET
from scripts.procedure_fit import RELEASE, STORE
from scripts.procedure_rulebook import train, model, evaluate
from scripts.middle_depth_budget import worker

SEED = 71093


def cohort():
    seen = {
        d
        for name in ("training", "development", "evaluation")
        for w in read(ROOT / f"rules-{name}.json")
        for d in w["documents"]
    }
    records = []
    for i in range(64):
        depth = 1 + i % 2 if i < 32 else 3
        j = i
        while True:
            w = world(f"replication-{SEED}", j, depth)
            if not seen.intersection(w["documents"]):
                break
            j += 64
        seen.update(w["documents"])
        records.append(w)
    save(ROOT / f"rules-seed{SEED}.json", records)


def run():
    original = read(RELEASE / "rules-k1.json")
    horizon = original["step"]
    if horizon != read(RELEASE / "rules-w2.json")["step"]:
        raise ValueError("original horizons differ")
    for arm in ("base", "r1", "k1", "w2"):
        dest = OUT / f"rules-eval-{SEED}" / (arm + ".json")
        if dest.exists():
            continue
        with worker(
            "procedure", f"rules-replication-{arm}", root=OUT, budgets=BUDGET
        ) as guard:
            f = Frozen()
            model(f, arm)
            if arm in ("k1", "w2"):
                train(f, arm, horizon, guard, seed=SEED)
                store = Store(root=STORE)
                generation = store.generations(f"p2/rules-{arm}-seed{SEED}")[0]
                with tempfile.TemporaryDirectory() as scratch:
                    p = Path(scratch) / "generation"
                    store.materialize(generation["manifest"], p)
                    delta = RELEASE / f"rules-{arm}-seed{SEED}.safetensors"
                    copyfile(p / "adapter.safetensors", delta)
                    save(
                        delta.with_suffix(".json"),
                        dict(
                            **read(p / "state.json"),
                            manifest=generation["manifest"],
                            sha256=digest(delta),
                        ),
                    )
            save(dest, evaluate(f, arm, f"seed{SEED}", guard))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("cohort", "run"))
    cohort() if parser.parse_args().action == "cohort" else run()
