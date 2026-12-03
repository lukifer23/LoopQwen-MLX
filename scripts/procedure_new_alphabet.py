"""Unseen four-state local transition programs, scored on frozen three-state students."""

import argparse
from collections import Counter
from loopqwen.data.rulebook import world
from loopqwen.io import save, read, digest
from loopqwen.v3.features import Frozen
from scripts.procedure_attempts import OUT, ROOT, BUDGET
from scripts.procedure_fit import RELEASE
from scripts.procedure_rulebook import evaluate, model
from scripts.middle_depth_budget import worker


def build():
    cohort = [
        world("four-state-transfer", i, 1 + i % 3, tuple("ABCD")) for i in range(32)
    ]
    rows = []
    for w in cohort:
        for e, doc in enumerate(w["documents"]):
            for q, question in enumerate(w["questions"]):
                gold = w["answers"][e][q]
                rows.append(
                    dict(
                        world=w["id"],
                        edition=e,
                        query=q,
                        depth=w["depth"],
                        gold=gold,
                        initial=w["paths"][e][q][0],
                        last=doc.strip()[-2],
                        fixed="A",
                    )
                )
    save(ROOT / "rules-four-state.json", cohort)
    save(
        OUT / "four-state-shortcuts.json",
        dict(
            input_sha=digest(ROOT / "rules-four-state.json"),
            by_answer=Counter(r["gold"] for r in rows),
            correct={
                k: sum(r[k] == r["gold"] for r in rows)
                for k in ("initial", "last", "fixed")
            },
            rows=rows,
        ),
    )


def run():
    for arm in ("base", "r1", "k1", "w2"):
        with worker(
            "procedure", "four-state-" + arm, root=OUT, budgets=BUDGET
        ) as guard:
            f = Frozen()
            model(f, arm)
            if arm in ("k1", "w2"):
                path = RELEASE / f"rules-{arm}.safetensors"
                if digest(path) != read(path.with_suffix(".json"))["sha256"]:
                    raise ValueError(path)
                f.text.load_weights(str(path), strict=False)
            rows = evaluate(f, arm, "four-state", guard)
            save(OUT / "four-state" / (arm + ".json"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("build", "run"))
    build() if p.parse_args().action == "build" else run()
