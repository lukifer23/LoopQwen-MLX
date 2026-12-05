"""Test the retention boundary at a fixed half-strength effective table update."""

from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_anchor_workload import workload
from scripts.generalist_calculator_results import paired
from scripts.generalist_campaign import commands
from scripts.generalist_filing_campaign import ARMS, CONTEXT, PARENT, grade_service
from scripts.generalist_fit import RELEASE
from scripts.generalist_material import OUT, ROOT
from scripts.generalist_weight_average import merge, names

STAGE = "filing-dose"
TAG = names(STAGE)[1]
ARM = TAG + "-q8"
LIMIT = ("generalist-filing-dose", 450)
FOLDER = OUT / STAGE


def retained(arm):
    path = OUT / "retention" / (arm + ".json")
    x = read(path)
    if x["weights"] != digest(RELEASE / (arm.removesuffix("-q8") + ".safetensors")):
        raise ValueError("Different likelihood release")
    base = read(OUT / "retention/base.json")
    if [r["id"] for r in x["rows"]] != [r["id"] for r in base["rows"]]:
        raise ValueError("Different native retention requests")
    losses = {
        k: x["summary"][k]["nll"] - base["summary"][k]["nll"]
        for k in ("books", "documentation")
    }
    return {
        "report": digest(path),
        "penalties": losses,
        "passed": max(losses.values()) <= 0.10,
    }


def main():
    built = merge(STAGE)
    run, grade = commands(Path("outputs/generalist-filing"), FOLDER / "commands.json")
    run("retention", ARM)
    run("retention_effects", ARM, "base")
    doses = {name: retained(name) for name in (PARENT, ARM, ARMS[1])}
    result = {
        "design": digest(ROOT / (STAGE + ".md")),
        "release": built["sha256"],
        "doses": doses,
        "retention_pass": doses[ARM]["passed"],
    }
    if doses[ARM]["passed"]:
        grade_service(ARM, run, grade)
        jobs, result["workload"] = workload(ARM)
        prior, _ = workload(PARENT)
        result["portfolio"] = {k: paired(v, prior[k]) for k, v in jobs.items()}
        effect = paired(
            read(CONTEXT / (ARM + ".json"))["complete"],
            read(CONTEXT / (PARENT + ".json"))["complete"],
        )
        result["expanded"] = effect
        result["eligible_for_replication"] = (
            effect["gain"] >= 0.05
            and effect["interval"][0] > 0
            and all(v["interval"][0] > -0.03 for v in result["portfolio"].values())
        )
    else:
        result["eligible_for_replication"] = False
    save(FOLDER / "result.json", result)
    print(doses, flush=True)


if __name__ == "__main__":
    main()
