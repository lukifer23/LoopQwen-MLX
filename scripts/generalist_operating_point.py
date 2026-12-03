"""Choose a single deployment precision on development before comparing longer responses."""

import argparse

from loopqwen.io import digest, read, save
from scripts.generalist_material import OUT


def select(arm):
    observations = {}
    folder = OUT / "scores/development/thinking/batch-8"
    control = read(OUT / "retention/base.json")["summary"]
    for variant in [arm, arm + "-q8"]:
        retain = OUT / "retention" / (variant + ".json")
        accuracy = folder / (variant + ".json")
        result = read(retain)["summary"]
        scores = read(accuracy)
        if len(scores["rows"]) != 224:
            raise ValueError(accuracy)
        penalties = {
            f: result[f]["nll"] - control[f]["nll"] for f in ("books", "documentation")
        }
        observations[variant] = {
            "penalties": penalties,
            "retention_ok": max(penalties.values()) <= 0.10,
            "macro": scores["macro"],
            "retention_sha": digest(retain),
            "score_sha": digest(accuracy),
        }
    four, eight = observations.values()
    if four["retention_ok"] and four["macro"] >= eight["macro"] - 0.02:
        selected = arm
    elif eight["retention_ok"]:
        selected = arm + "-q8"
    elif four["retention_ok"]:
        selected = arm
    else:
        selected = arm + "-bf16"
    save(
        OUT / "operating-point" / (arm + ".json"),
        {
            "selected": selected,
            "development": observations,
            "status": "diagnostic BF16"
            if selected.endswith("-bf16")
            else "selected for common external comparison pending quality gate",
        },
    )
    return selected


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    print(select(p.parse_args().arm))
