"""Execute declared actions from long-budget ordinary replies and rescore numerical questions."""

from collections import Counter

from loopqwen.generalist_calculator import deliver
from loopqwen.io import digest, read, save
from scripts.generalist_content import content
from scripts.generalist_decision_results import HARD
from scripts.generalist_decision_teacher import ARMS, FOLDER, TEACHER
from scripts.generalist_material import DATA, OUT
from scripts.generalist_score import grade


def audit(arm):
    raw = OUT / "generation/development/thinking-long/batch-8" / arm
    cohort = DATA / "development.json"
    gold = {r["id"]: r for r in read(cohort)}
    actions = Counter()
    scores = Counter()
    changed = []
    identities = {}
    seen = set()
    for p in sorted(raw.glob("*.json")):
        pack = read(p)
        if pack["identity"]["cohort"] != digest(cohort):
            raise ValueError(p)
        identities[str(p)] = digest(p)
        for r in pack["rows"]:
            g = gold[r["id"]]
            if r["id"] in seen:
                raise ValueError("Repeated request")
            seen.add(r["id"])
            a = deliver(r["visible"], finished=not r["capped"])
            actions[a["status"]] += 1
            if g["family"] not in {"financial-reports", "grade-school-math"}:
                continue
            scores["numeric_requests"] += 1
            for suffix, answer in (("raw", r["visible"]), ("delivered", a["answer"])):
                scores["strict_" + suffix] += not r["capped"] and grade(g, answer)
                scores["content_" + suffix] += content(g, answer)
            if a["status"] != "ordinary":
                changed.append(
                    {
                        "id": r["id"],
                        "action": a,
                        "gold": g["gold"],
                        "cap_reached": r["capped"],
                    }
                )
    if len(seen) != 224 or scores["numeric_requests"] != 64:
        raise ValueError(arm)
    return {
        "scores": scores,
        "all_action_statuses": actions,
        "numeric_actions": changed,
        "raw": identities,
    }


if __name__ == "__main__":
    results = {arm: audit(arm) for arm in ("base", TEACHER, *HARD, *ARMS)}
    save(FOLDER / "long-numeric-actions.json", results)
    for name, r in results.items():
        print(name, r["scores"], r["all_action_statuses"])
