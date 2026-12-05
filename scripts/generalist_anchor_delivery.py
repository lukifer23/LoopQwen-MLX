"""Separate an executable answer from a recoverable number at the two matched objectives."""

from collections import Counter, defaultdict

from loopqwen.io import digest, read, save
from scripts.generalist_anchor_data import ACTORS, FOLDER
from scripts.generalist_calculator_results import FOLDER as EXHIBITS
from scripts.generalist_calculator_results import correct, numeric, paired, rows_for
from scripts.generalist_score import numeric as last_number


def last_ordinary(action):
    if action["status"] == "ordinary" and numeric(action["answer"]) is None:
        return last_number(action["answer"])
    return None


def analyze():
    results = {}
    for corpus, split, unit in (
        ("exhibits", "calculator-exhibits", "company"),
        ("calculator-tatqa", "calculator-tatqa", "sampling_unit"),
    ):
        jobs = {}
        by_arm = {}
        for arm in ACTORS:
            path = EXHIBITS / corpus / (arm + ".json")
            src = read(path)
            raw = {r["id"]: r for _, b in rows_for(arm, split) for r in b["rows"]}
            groups = defaultdict(list)
            answers = {}
            counts = Counter()
            for row in src["rows"]:
                r = raw[row["id"]]
                action = row["delivery"]
                ans = action["answer"]
                if r["visible"] != row["assistant_visible"]:
                    raise ValueError("Different free generation")
                changed = row["id"].endswith("/0")
                hit = not r["capped"] and correct(ans, row["gold"], changed)
                if hit != row["correct"]:
                    raise ValueError("Original scalar score disagrees")
                # The alternate extraction is used only on finished ordinary text.
                # It can match a stray number and has no place in the released score.
                value = last_ordinary(action)
                recovered = not r["capped"] and (
                    hit
                    or (value is not None and correct(str(value), row["gold"], changed))
                )
                groups[row[unit]].append(recovered)
                answers[row["id"]] = dict(
                    gold=row["gold"],
                    answer=ans,
                    status=action["status"],
                    strict=hit,
                    last_number=value,
                    extracted=recovered,
                )
                if changed:
                    counts["affected_" + action["status"]] += 1
                    counts["affected_finished"] += not r["capped"]
                    counts["affected_extra_numeric_matches"] += int(
                        recovered and not hit
                    )
                else:
                    counts["stable_extra_numeric_matches"] += int(recovered and not hit)
            if (
                any(len(v) != 4 for v in groups.values())
                or groups.keys() != src["complete"].keys()
            ):
                raise ValueError("Different company groups")
            alt = {k: all(v) for k, v in groups.items()}
            jobs[arm] = (src["complete"], alt)
            by_arm[arm] = {
                "original": digest(path),
                "counts": counts,
                "answers": answers,
                "strict_complete": sum(src["complete"].values()),
                "alternate_complete": sum(alt.values()),
                "additional": paired(alt, src["complete"]),
            }
        effects = [paired(jobs[ACTORS[1]][i], jobs[ACTORS[0]][i]) for i in range(2)]
        results[corpus] = {
            "arms": by_arm,
            "matched_scalar": effects[0],
            "matched_alternate": effects[1],
        }
    save(
        FOLDER / "answer-delivery.json",
        {
            "results": results,
            "scope": "Open diagnostic selected after inspecting two TAT-QA replies. The alternative preserves accepted scalar values and applies the pre-existing ordinary scorer's last numeric extraction only to completed ordinary text. Incidental matching values can pass. The registered action and score stay in the strict columns.",
        },
    )


if __name__ == "__main__":
    analyze()
