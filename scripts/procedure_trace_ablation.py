"""Replace verified training paths with final labels on the same sources and model."""

from loopqwen.io import read, save
from loopqwen.v3.features import Frozen
from loopqwen.store import Store
from scripts.procedure_release import publish_rule_generation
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
        publish_rule_generation(store, g, RELEASE / "rules-k1-answers.safetensors")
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
