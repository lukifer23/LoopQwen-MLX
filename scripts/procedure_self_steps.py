"""Compare free composition with externally carried, model-generated intermediate states."""

import argparse
import time
from loopqwen.data.rulebook import answer, world
from loopqwen.io import read, save, digest
from loopqwen.procedure_depth import ask, ask_steps, write, sync_cache
from loopqwen.v3.features import Frozen
from scripts.middle_depth_budget import worker
from scripts.procedure_attempts import BUDGET, OUT, ROOT
from scripts.procedure_fit import RELEASE
from scripts.procedure_rulebook import model

COHORT = ROOT / "rules-self-steps.json"
PIN = ROOT / "rules-self-steps-sha.json"
DESIGN = ROOT / "self-steps.md"


def build():
    seen = {
        d
        for split in (
            "training",
            "development",
            "evaluation",
            "four-state",
            "confirmation",
            "seed71093",
        )
        for w in read(ROOT / f"rules-{split}.json")
        for d in w["documents"]
    }
    data = []
    for i in range(60):
        j = i
        while True:
            w = world("self-steps", j, 1 + i % 3)
            if not seen.intersection(w["documents"]):
                break
            j += 60
        data.append(w)
        seen.update(w["documents"])
    save(COHORT, data)
    save(PIN, dict(cohort=digest(COHORT), registration=digest(DESIGN)))


def reference():
    rows = []
    for w in read(COHORT):
        for e, document in enumerate(w["documents"]):
            for q, question in enumerate(w["questions"]):
                start = time.perf_counter()
                result = answer(document, question)
                seconds = time.perf_counter() - start
                if result["path"] != w["paths"][e][q]:
                    raise ValueError("independent intermediate paths disagree")
                rows.append(
                    dict(world=w["id"], edition=e, query=q, seconds=seconds, **result)
                )
    save(OUT / "self-steps-execution.json", dict(cohort=digest(COHORT), rows=rows))


def evaluate(arm):
    signature = read(PIN)
    if (
        digest(COHORT) != signature["cohort"]
        or digest(DESIGN) != signature["registration"]
    ):
        raise ValueError("self-steps enrollment changed")
    costs = [read(p) for p in (OUT / "charges").glob("*.json")]
    previous = sum(c["seconds"] for c in costs if c["job"].startswith("self-steps-"))
    with worker("procedure", "self-steps-" + arm, root=OUT, budgets=BUDGET) as guard:
        start = time.monotonic()
        f = Frozen()
        model(f, arm)
        identity = f.revision
        if arm != "base":
            delta = RELEASE / f"rules-{arm}.safetensors"
            identity = digest(delta)
            if read(delta.with_suffix(".json"))["sha256"] != identity:
                raise ValueError(delta)
            f.text.load_weights(str(delta), strict=False)
        f.text.eval()
        rows = []
        for i, w in enumerate(read(COHORT)):
            for e, document in enumerate(w["documents"]):
                begin = time.monotonic()
                cache = write(f.text, f.tokenizer.encode(document), 1)
                sync_cache(cache)
                setup = time.monotonic() - begin
                for q, question in enumerate(w["questions"]):
                    modes = ["short", "stepwise"]
                    if (i + e + q) % 2:
                        modes.reverse()
                    for mode in modes:
                        tick = time.monotonic()
                        result = (
                            ask(
                                f.text,
                                f.tokenizer,
                                cache,
                                1,
                                1,
                                f.tokenizer.encode(question),
                            )
                            if mode == "short"
                            else ask_steps(f.text, f.tokenizer, cache, 1, 1, question)
                        )
                        result["seconds"] = time.monotonic() - tick
                        rows.append(
                            dict(
                                world=w["id"],
                                depth=w["depth"],
                                edition=e,
                                query=q,
                                mode=mode,
                                gold=w["answers"][e][q],
                                correct=result["pick"] == w["answers"][e][q],
                                write_seconds=setup,
                                **result,
                            )
                        )
                        guard()
                        if previous + time.monotonic() - start > 240:
                            raise TimeoutError("self-steps budget")
        save(
            OUT / "self-steps" / (arm + ".json"),
            dict(identity=identity, signature=signature, rows=rows),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=("build", "reference", "base", "k1", "k1-seed71093")
    )
    a = p.parse_args()
    if a.action == "build":
        build()
    elif a.action == "reference":
        reference()
    else:
        evaluate(a.action)
