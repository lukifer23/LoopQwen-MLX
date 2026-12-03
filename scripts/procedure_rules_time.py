"""Continue the frozen rulebook twin until it spends the W2 writer's optimizer seconds."""

from loopqwen.io import read, save
from loopqwen.store import Store
from loopqwen.v3.features import Frozen
from scripts.procedure_release import publish_rule_generation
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
        train(f, "k1", parent["step"] * 2, guard, time_target=target)
        generation = store.generations(line)[0]
        dest = RELEASE / "rules-time.safetensors"
        publish_rule_generation(
            store,
            generation,
            dest,
            minimum_seconds=target,
            extra=dict(target=target, parent=parent["manifest"]),
        )
        f.text.load_weights(str(dest), strict=False)
        save(OUT / "rules-eval" / "time.json", evaluate(f, "k1", "evaluation", guard))


if __name__ == "__main__":
    run()
