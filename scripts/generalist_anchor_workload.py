"""Price one fixed portfolio of ordinary requests and complete publisher jobs per release."""

import math

from loopqwen.io import digest, read, save
from scripts.generalist_anchor_campaign import PROGRAM, PROTOCOL
from scripts.generalist_anchor_data import ACTORS, FOLDER
from scripts.generalist_calculator_results import FOLDER as EXHIBITS
from scripts.generalist_calculator_results import PARENT, paired
from scripts.generalist_material import OUT
from scripts.generalist_rehearsal_repeat import ARM as REPEAT


def workload(arm):
    scores = OUT / "scores/development" / PROTOCOL / "batch-8" / (arm + ".json")
    ordinary = read(scores)
    seen = set()
    quality = {}
    for row in ordinary["rows"]:
        group = (row["family"], row["group"])
        if row["id"] in quality or group in seen:
            raise ValueError("Repeated ordinary request or source")
        seen.add(group)
        quality[row["id"]] = bool(row["primary"])
    sources = {str(scores): digest(scores)}
    jobs = {"ordinary": quality}
    seconds = {"ordinary": ordinary["seconds"]}
    for family in ("exhibits", "calculator-tatqa"):
        path = EXHIBITS / family / (arm + ".json")
        results = read(path)
        if len(results["rows"]) != 4 * len(results["complete"]):
            raise ValueError("Publisher job does not comprise four answers")
        jobs[family] = results["complete"]
        seconds[family] = results["service_plus_delivery_seconds"]
        sources[str(path)] = digest(path)
    if [len(worlds) for worlds in jobs.values()] != [224, 64, 52]:
        raise ValueError("Different ordinary or publisher enrollment")
    solved = {family: sum(outcomes.values()) for family, outcomes in jobs.items()}
    total = sum(seconds.values())
    return jobs, {
        "sources": sources,
        "correct": solved,
        "seconds": seconds,
        "total_correct": sum(solved.values()),
        "total_seconds": total,
        "correct_jobs_per_minute": 60 * sum(solved.values()) / total,
    }


def main():
    arms = ("base", PARENT, PROGRAM, *ACTORS, REPEAT)
    jobs, summary = {}, {}
    for arm in arms:
        jobs[arm], summary[arm] = workload(arm)
    charges = [read(p) for p in (OUT / "charges").glob("*.json")]
    for arm in (*ACTORS, REPEAT):
        matched = summary[arm]
        matched["vs_program"] = {
            task: paired(jobs[arm][task], jobs[PROGRAM][task]) for task in jobs[arm]
        }
        # The complete soft-target production run is charged to either continuation.
        # The program reader and teacher already exist when timing this continuation.
        names = {"ordinary-anchor/soft", arm.removesuffix("-q8")}
        records = [r for r in charges if r["job"] in names]
        if {r["job"] for r in records} != names or any(
            r["status"] != "finished" for r in records
        ):
            raise ValueError("Missing completed continuation charges")
        matched["fit_and_soft_teacher_worker_seconds"] = sum(
            r["seconds"] for r in records
        )
        saving = summary[PROGRAM]["total_seconds"] - matched["total_seconds"]
        matched["seconds_saved_per_portfolio"] = saving
        matched["first_whole_portfolio_repaying_continuation"] = (
            math.ceil(matched["fit_and_soft_teacher_worker_seconds"] / saving)
            if saving > 0
            else None
        )
    repeated = summary[REPEAT]
    first = summary[ACTORS[0]]
    for model in (first, repeated):
        baseline = summary[PROGRAM]
        gains = model["vs_program"]
        model["practical_conditions"] = {
            "ordinary_gain": gains["ordinary"]["gain"] >= 0.05,
            "finqa_complete": gains["exhibits"]["gain"] >= 0,
            "tatqa_complete": gains["calculator-tatqa"]["gain"] >= 0,
            "service_time": model["total_seconds"] <= 0.75 * baseline["total_seconds"],
        }
    save(
        FOLDER / "workload.json",
        {
            "practical_repeated": all(
                all(model["practical_conditions"].values())
                for model in (first, repeated)
            ),
            "scope": "Exploratory observed workload. One shared release, 224 ordinary requests, 64 FinQA and 52 TAT-QA four-answer jobs. One pass through the workload has 688 requests and 340 scorable jobs. Service timings exclude initial model load. Separate training charge includes generating soft labels. No assumed traffic mix outside this workload.",
            "arms": summary,
        },
    )
    for arm in arms:
        result = summary[arm]
        print(
            arm,
            result["total_correct"],
            "of 340",
            round(result["total_seconds"], 2),
            "seconds",
        )


if __name__ == "__main__":
    main()
