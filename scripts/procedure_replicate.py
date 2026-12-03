"""Independent initialization and independent material-edit world replication."""

import argparse
from loopqwen.data.procedure import world
from loopqwen.io import read, save
from loopqwen.v3 import features
from scripts.procedure_fit import fit, evaluate
from scripts.procedure_attempts import ROOT, OUT, BUDGET
from scripts.middle_depth_budget import worker


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("cohort", "fit", "evaluate"))
    p.add_argument("--arm", choices=("twin", "recurrent", "base"), default="base")
    a = p.parse_args()
    if a.action == "cohort":
        cases = [world("replication-63119", i, "single") for i in range(32)]
        banned = {row["doc"] for row in read(ROOT / "matched-training.json")}
        banned.update(
            doc for w in read(ROOT / "development.json") for doc in w["documents"]
        )
        if any(doc in banned for w in cases for doc in w["documents"]):
            raise ValueError("overlapping replication document")
        save(ROOT / "replication.json", cases)
        return
    with worker(
        "procedure", "replication-" + a.action + "-" + a.arm, root=OUT, budgets=BUDGET
    ) as guard:
        f = features.Frozen()
        if a.action == "fit":
            if a.arm == "base":
                raise ValueError("Base comparator is frozen")
            fit(f, a.arm, 192, guard, seed=63119)
        else:
            tag = a.arm if a.arm == "base" else f"{a.arm}-seed63119-192"
            evaluate(f, tag, guard, panel="replication", directory="replication")


if __name__ == "__main__":
    main()
