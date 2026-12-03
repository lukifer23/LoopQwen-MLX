"""Continue the frozen rulebook twin until it spends the W2 writer's optimizer seconds."""

import tempfile
from pathlib import Path
from shutil import copyfile
from loopqwen.io import read, save, digest
from loopqwen.store import Store
from loopqwen.v3.features import Frozen
from scripts.procedure_attempts import OUT, BUDGET
from scripts.procedure_fit import RELEASE, STORE
from scripts.procedure_rulebook import model, train, evaluate
from scripts.middle_depth_budget import worker


def run():
    target = read(RELEASE / "rules-w2.json")["seconds"]
    parent = read(RELEASE / "rules-k1.json")
    with worker("procedure", "rules-time-matched", root=OUT, budgets=BUDGET) as guard:
        f = Frozen()
        model(f, "k1")
        store = Store(root=STORE)
        line = "p2/rules-k1-time"
        generations = store.generations(line)
        if (
            not generations
            or read(OUT / "rules-fit-time" / f"k1-{generations[0]['step']}.json")[
                "seconds"
            ]
            < target
        ):
            train(f, "k1", parent["step"] * 2, guard, time_target=target)
        generation = store.generations(line)[0]
        with tempfile.TemporaryDirectory() as scratch:
            p = Path(scratch) / "generation"
            store.materialize(generation["manifest"], p)
            dest = RELEASE / "rules-time.safetensors"
            copyfile(p / "adapter.safetensors", dest)
            data = read(p / "state.json")
            if data["seconds"] < target:
                raise ValueError("time allowance not consumed")
            save(
                dest.with_suffix(".json"),
                dict(
                    **data,
                    target=target,
                    parent=parent["manifest"],
                    sha256=digest(dest),
                    manifest=generation["manifest"],
                ),
            )
            f.text.load_weights(str(dest), strict=False)
        save(OUT / "rules-eval" / "time.json", evaluate(f, "k1", "evaluation", guard))


if __name__ == "__main__":
    run()
