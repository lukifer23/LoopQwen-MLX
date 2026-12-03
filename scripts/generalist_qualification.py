"""Check the registered content and service criteria before opening independent answers."""

from loopqwen.io import digest, read
from scripts.generalist_material import OUT


def confirmations(arms):
    if (
        len(arms) != 2
        or arms[0].replace("-12031-", "-28019-", 1) != arms[1]
        or arms[0] == arms[1]
    ):
        raise ValueError("Expected independent fits of one selected recipe")
    reports = {}
    for arm in arms:
        reports[arm] = {}
        for protocol in ("thinking", "thinking-long"):
            path = OUT / "comparison/development" / protocol / (arm + ".json")
            if not path.exists():
                reports[arm][protocol] = {"qualified": False, "missing": str(path)}
                continue
            record = read(path)
            if record["candidate"] != arm or record["control"] != "base":
                raise ValueError(path)
            content = record["screen"]
            if sum(v["n"] for v in content["families"].values()) != 224:
                raise ValueError("Partial development content screen")
            reports[arm][protocol] = {
                "qualified": content["quality_threshold"],
                "macro": content["macro_gain"],
                "comparison_sha256": digest(path),
            }
    return {
        "arms": reports,
        "passed": all(
            x["qualified"] for stages in reports.values() for x in stages.values()
        ),
    }


def require_pair(arm):
    candidates = []
    for path in (
        OUT / "selection/replication.json",
        OUT / "trajectory-campaign/replication.json",
        OUT / "grounded-work/replication.json",
        OUT / "revision-campaign/replication.json",
    ):
        if not path.exists():
            continue
        result = read(path)
        if not result["eligible_for_independent_endpoints"]:
            continue
        if "first" in result:
            pair = [result["first"], result["second"]["arm"]]
        else:
            pair = [
                read(path.with_name("selection.json"))["selected"]["arm"],
                result["arm"]["arm"],
            ]
        if arm == "base" or arm in pair:
            candidates.append(confirmations(pair))
    if not any(c["passed"] for c in candidates):
        raise ValueError(
            "Independent generation requires two fitted seeds passing the registered development and content criteria. "
            + str(candidates)
        )
