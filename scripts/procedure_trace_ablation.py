"""Replace verified training paths with final labels on the same sources and model."""

import tempfile
from pathlib import Path
from shutil import copyfile
from loopqwen.io import read, save, digest
from loopqwen.v3.features import Frozen
from loopqwen.store import Store
from scripts.procedure_rulebook import model, train, evaluate
from scripts.procedure_attempts import OUT, BUDGET
from scripts.procedure_fit import RELEASE, STORE
from scripts.middle_depth_budget import worker


def run():
    horizon = read(RELEASE / "rules-k1.json")["step"]
    with worker("procedure", "rules-answers-only", root=OUT, budgets=BUDGET) as guard:
        f = Frozen()
        model(f, "k1")
        train(f, "k1", horizon, guard, supervise_paths=False)
        store = Store(root=STORE)
        g = store.generations("p2/rules-k1-answers")[0]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "generation"
            store.materialize(g["manifest"], p)
            delta = RELEASE / "rules-k1-answers.safetensors"
            copyfile(p / "adapter.safetensors", delta)
            save(
                delta.with_suffix(".json"),
                dict(
                    **read(p / "state.json"),
                    sha256=digest(delta),
                    manifest=g["manifest"],
                ),
            )
        save(
            OUT / "rules-eval" / "answers-only.json",
            evaluate(f, "k1", "evaluation", guard),
        )
        save(
            OUT / "four-state" / "answers-only.json",
            evaluate(f, "k1", "four-state", guard),
        )


if __name__ == "__main__":
    run()
