"""Intervene on the intermediate station in a two-operation request."""

import argparse
import time

from loopqwen.data.rulebook import STATES, execute
from loopqwen.io import digest, read, save
from loopqwen.procedure_depth import ask, sync_cache, write
from loopqwen.v3.features import Frozen
from scripts.middle_depth_budget import worker
from scripts.procedure_attempts import BUDGET, OUT, ROOT
from scripts.procedure_fit import RELEASE
from scripts.procedure_rulebook import model


def run(arm, guard):
    frozen = Frozen()
    model(frozen, arm)
    identity = frozen.revision
    if arm == "k1":
        delta = RELEASE / "rules-k1.safetensors"
        identity = digest(delta)
        if identity != read(delta.with_suffix(".json"))["sha256"]:
            raise ValueError(delta)
        frozen.text.load_weights(str(delta), strict=False)
    frozen.text.eval()
    worlds = [w for w in read(ROOT / "rules-evaluation.json") if w["depth"] == 2]
    original = {
        w["id"]: w["results"] for w in read(OUT / "rules-eval" / (arm + ".json"))
    }
    records = []
    for w in worlds:
        for e, document in enumerate(w["documents"]):
            start = time.perf_counter()
            cache = write(frozen.text, frozen.tokenizer.encode(document), 1)
            sync_cache(cache)
            write_seconds = time.perf_counter() - start
            for q, question in enumerate(w["questions"]):
                path = w["paths"][e][q]
                operation = question.split(" then ")[-1].split(".")[0]
                correct_state = path[-2]
                wrong_state = STATES[(STATES.index(correct_state) + 1) % len(STATES)]
                baseline = next(
                    r
                    for r in original[w["id"]]
                    if r["edition"] == e and r["query"] == q
                )
                for condition, state in (
                    ("verified", correct_state),
                    ("wrong", wrong_state),
                ):
                    suffix = f"Start at {state}. Apply {operation}. Where do you finish?\nFINAL:"
                    expected = execute(document, state, [operation])[-1]
                    if (expected == path[-1]) != (condition == "verified"):
                        raise ValueError("invalid one-boundary intervention")
                    ids = frozen.tokenizer.encode(suffix)
                    output = ask(frozen.text, frozen.tokenizer, cache, 1, 1, ids)
                    records.append(
                        dict(
                            world=w["id"],
                            edition=e,
                            query=q,
                            condition=condition,
                            intermediate=state,
                            original_question=question,
                            suffix=suffix,
                            suffix_ids=ids,
                            original_text=baseline["text"],
                            original_correct=baseline["correct"],
                            write_seconds=write_seconds,
                            gold=path[-1],
                            implied=expected,
                            **output,
                        )
                    )
                    guard()
    save(OUT / "intermediate" / (arm + ".json"), dict(identity=identity, rows=records))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("base", "k1"))
    a = p.parse_args()
    with worker(
        "procedure", "intermediate-" + a.arm, root=OUT, budgets=BUDGET
    ) as guard:
        run(a.arm, guard)
