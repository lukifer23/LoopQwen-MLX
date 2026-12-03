"""Frozen, stratified confirmation of shared single-operation acquisition."""

import argparse
import time
from loopqwen.io import read, save, digest
from loopqwen.data.rulebook import world
from loopqwen.v3.features import Frozen
from scripts.procedure_attempts import ROOT, OUT, BUDGET
from scripts.procedure_fit import RELEASE
from scripts.procedure_rulebook import model, evaluate
from scripts.middle_depth_budget import worker


def build():
    seen = {
        doc
        for name in ("training", "evaluation", "development", "seed71093", "four-state")
        for w in read(ROOT / f"rules-{name}.json")
        for doc in w["documents"]
    }
    rows = []
    for i in range(360):
        j = i
        while True:
            w = world("shared-confirmation", j, 1 + i % 3)
            if not seen.intersection(w["documents"]):
                break
            j += 360
        seen.update(w["documents"])
        rows.append(w)
    path = ROOT / "rules-confirmation.json"
    save(path, rows)
    save(
        ROOT / "rules-confirmation-sha.json",
        dict(
            sha=digest(path),
            registration=digest(ROOT / "shared-confirmation.json"),
            worlds=len(rows),
        ),
    )


def run():
    p = ROOT / "rules-confirmation.json"
    signature = read(ROOT / "rules-confirmation-sha.json")
    if (
        digest(p) != signature["sha"]
        or digest(ROOT / "shared-confirmation.json") != signature["registration"]
    ):
        raise ValueError("confirmation enrollment")
    for tag in ("base", "r1", "k1", "w2", "k1-seed71093", "w2-seed71093"):
        dest = OUT / "shared-confirmation" / (tag + ".json")
        if dest.exists():
            continue
        prior = [read(q) for q in (OUT / "charges").glob("*.json")]
        spent = sum(
            x.get("seconds", 0) for x in prior if x["job"].startswith("confirm-rules-")
        )
        if spent >= 1800:
            raise TimeoutError("confirmation wall budget")
        start = time.monotonic()
        arm = tag.split("-")[0]
        with worker(
            "procedure", "confirm-rules-" + tag, root=OUT, budgets=BUDGET
        ) as guard:

            def check():
                guard()
                if spent + time.monotonic() - start >= 1800:
                    raise TimeoutError("confirmation wall budget")

            f = Frozen()
            model(f, arm)
            if arm in ("k1", "w2"):
                delta = RELEASE / f"rules-{tag}.safetensors"
                if digest(delta) != read(delta.with_suffix(".json"))["sha256"]:
                    raise ValueError(tag)
                f.text.load_weights(str(delta), strict=False)
            save(dest, evaluate(f, arm, "confirmation", check))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("build", "run"))
    build() if p.parse_args().action == "build" else run()
