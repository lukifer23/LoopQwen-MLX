"""Apply all four writer/reader schedules to the positive one-operation rule learner."""

from loopqwen.io import read, save, digest
from loopqwen.v3.features import Frozen
from scripts.procedure_fit import RELEASE
from scripts.procedure_rulebook import model, evaluate
from scripts.procedure_attempts import OUT, BUDGET
from scripts.middle_depth_budget import worker


def run():
    path = RELEASE / "rules-w2.safetensors"
    sha = read(path.with_suffix(".json"))["sha256"]
    if digest(path) != sha:
        raise ValueError(path)
    with worker("procedure", "rules-crossings", root=OUT, budgets=BUDGET) as guard:
        f = Frozen()
        model(f, "w2")
        f.text.load_weights(str(path), strict=False)
        for w, r in ((1, 1), (1, 2), (2, 2)):
            dest = OUT / "rules-crossings" / f"{w}{r}.json"
            if not dest.exists():
                save(
                    dest,
                    dict(
                        sha256=sha,
                        writer=w,
                        reader=r,
                        rows=evaluate(f, "w2", "evaluation", guard, schedule=(w, r)),
                    ),
                )


if __name__ == "__main__":
    run()
