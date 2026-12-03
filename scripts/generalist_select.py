"""Freeze one shared deployment release from complete development and retention evidence."""

import argparse

from loopqwen.io import digest, read, save
from scripts.generalist_evaluate import serving_arm
from scripts.generalist_material import OUT, ROOT


def evidence(arm):
    score_path = OUT / "scores/development/thinking/batch-8" / (arm + ".json")
    effect_path = OUT / "comparison/development/thinking" / (arm + ".json")
    retain_path = OUT / "retention" / (arm + ".json")
    paths = (score_path, effect_path, retain_path)
    if not all(p.is_file() for p in paths):
        return {"arm": arm, "missing": [str(p) for p in paths if not p.is_file()]}
    scores, effects, retain = [read(p) for p in paths]
    control = read(OUT / "retention/base.json")["summary"]
    if len({r["group"] for r in scores["rows"]}) != 224 or len(scores["rows"]) != 224:
        raise ValueError("Expected one development answer per source group")
    correct = effects["primary"]
    if sum(x["n"] for x in correct["families"].values()) != 224:
        raise ValueError("Incomplete paired development comparison")
    p, bits = serving_arm(arm)
    if p is None or digest(p) != retain["weights"] or retain["bits"] != (bits or 16):
        raise ValueError("Deployment weights differ across tasks")
    penalties = {
        f: retain["summary"][f]["nll"] - control[f]["nll"]
        for f in ("books", "documentation")
    }
    prose = max(penalties.values()) <= 0.10
    broad = (
        correct["quality_threshold"] and effects["service"]["speed_threshold"] and prose
    )
    return {
        "arm": arm,
        "weights": retain["weights"],
        "precision": retain["bits"],
        "macro": scores["macro"],
        "worst_domain_gain": min(f["gain"] for f in correct["families"].values()),
        "seconds": scores["seconds"],
        "prose_penalties": penalties,
        "prose_ok": prose,
        "development_pass": broad,
        "measurement_hashes": {str(p): digest(p) for p in paths},
    }


def freeze(seed, precision, *, require_all=False):
    result = OUT / "selection" / (str(seed) + ".json")
    design = digest(ROOT / "replication.md")
    if result.exists():
        old = read(result)
        if require_all and any("missing" in row for row in old["arms"]):
            raise ValueError("Frozen selection includes missing measurements")
        if old["registration"] != design or evidence(old["selected"]) != old["winner"]:
            raise ValueError("Frozen selection or its evidence differs")
        return old
    names = [
        f"{prefix}-{seed}-{n}{suffix}"
        for prefix, ns in [("seed", (768, 3072)), ("distilled", (1024, 4096))]
        for n in ns
        for suffix in ("", "-q8")
    ]
    names.extend(f"preference-{seed}-{n}{precision}" for n in (512, 2048))
    if precision == "-bf16":
        names.append(f"distilled-{seed}-4096-bf16")
    records = [evidence(n) for n in names]
    ready = [r for r in records if "missing" not in r]
    if require_all and len(ready) != len(records):
        raise ValueError(
            "Early replication needs every first-seed selection measurement"
        )
    if not ready:
        raise ValueError("No complete candidate measurements")
    winner = max(
        ready,
        key=lambda r: (
            r["development_pass"],
            r["prose_ok"],
            r["worst_domain_gain"],
            r["macro"],
            -r["seconds"],
        ),
    )
    value = {
        "registration": design,
        "seed": seed,
        "selected": winner["arm"],
        "winner": winner,
        "arms": records,
    }
    save(result, value)
    print(winner)
    return value


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", help="Show evidence for one completed release")
    print(evidence(p.parse_args().arm))
