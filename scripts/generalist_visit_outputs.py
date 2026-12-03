"""Find the first observed token difference when the extra attention visit is enabled."""

from collections import Counter
from itertools import takewhile

from loopqwen.io import digest, read, save
from scripts.generalist_material import OUT


def audit(arm):
    streams = []
    inputs = {}
    ids = []
    for name in (arm + "-once", arm):
        root = OUT / "generation/development/thinking/batch-8" / name
        score = OUT / "scores/development/thinking/batch-8" / (name + ".json")
        inputs[str(score)] = digest(score)
        scored = {r["id"]: r for r in read(score)["rows"]}
        raw = []
        for p in sorted(root.glob("*.json")):
            batch = read(p)
            identity = batch["identity"]
            if not ids or identity != ids[-1]:
                ids.append(identity)
            inputs[str(p)] = digest(p)
            for r in batch["rows"]:
                result = scored[r["id"]]
                if (result["family"], result["group"], result["capped"]) != (
                    r["family"],
                    r["group"],
                    r["capped"],
                ):
                    raise ValueError(r["id"])
                raw.append((r, result["primary"]))
        if (
            len(raw) != 224
            or len(scored) != 224
            or len({r["group"] for r, _ in raw}) != 224
        ):
            raise ValueError("Incomplete or duplicate sources")
        streams.append(raw)
    if len(ids) != 2 or ids[0] != dict(ids[1], model=ids[1]["model"] + "/single-visit"):
        raise ValueError("Schedules differ in more than the physical visit")
    sums = Counter()
    events = []
    for (one, x), (two, y) in zip(*streams, strict=True):
        if (one["id"], one["prompt_tokens"]) != (two["id"], two["prompt_tokens"]):
            raise ValueError("Unmatched prompts")
        a, b = (r["ids"] for r in (one, two))
        prefix = sum(
            1
            for _ in takewhile(lambda pair: pair[0] == pair[1], zip(a, b, strict=False))
        )
        if a == b:
            where = "identical"
        elif 248069 in a[:prefix]:
            where = "after_shared_thought_close"
        elif 248069 in (a[prefix : prefix + 1] + b[prefix : prefix + 1]):
            where = "close_in_one_branch"
        else:
            where = "during_open_thought"
        outcome = (
            "rescued"
            if y and not x
            else "spoiled"
            if x and not y
            else "both_correct"
            if x
            else "both_wrong"
        )
        sums[(outcome, where)] += 1
        if x != y:
            events.append(
                {
                    "id": one["id"],
                    "family": one["family"],
                    "outcome": outcome,
                    "first_difference": where,
                    "shared_generated_tokens": prefix,
                    "single_visible": one["visible"],
                    "repeated_visible": two["visible"],
                    "single_capped": one["capped"],
                    "repeated_capped": two["capped"],
                }
            )
    result = {
        "arm": arm,
        "inputs": inputs,
        "counts": {
            out: {k: v for (o, k), v in sums.items() if o == out}
            for out in sorted({o for o, _ in sums})
        },
        "changed_exact": events,
        "scope": "First observed greedy token divergence from a common token prefix. This location does not identify an unobserved latent decision or establish the truth of printed reasoning.",
    }
    save(OUT / "visit-outputs" / (arm + ".json"), result)
    print(arm, result["counts"])
    for r in events:
        print(
            r["id"],
            r["outcome"],
            r["first_difference"],
            r["shared_generated_tokens"],
            repr(r["single_visible"][:65]),
            repr(r["repeated_visible"][:65]),
        )


if __name__ == "__main__":
    for arm in ("distilled-12031-4096-q8", "preference-12031-2048-q8"):
        audit(arm)
