"""Locate paired financial successes and failures in the edited or stable question."""

from collections import Counter, defaultdict

from loopqwen.io import digest, read, save
from scripts.generalist_calculator_results import FOLDER, numeric
from scripts.generalist_modulation_fit import ARMS, DEST
from scripts.generalist_service_precision import ARM as QBASE
from scripts.generalist_service_scale_fit import PARENT


def editions(arm):
    sources, files = {}, {}
    for corp, field in (("exhibits", "company"), ("calculator-tatqa", "sampling_unit")):
        file = FOLDER / corp / (arm + ".json")
        measured = read(file)
        files[str(file)] = digest(file)
        forks = defaultdict(dict)
        for row in measured["rows"]:
            source = row[field]
            _, edition, question = row["id"].rsplit("/", 2)
            key = (int(edition), int(question))
            if key in forks[source]:
                raise ValueError("Duplicate financial fork")
            forks[source][key] = row
        if forks.keys() != measured["complete"].keys():
            raise ValueError("Different source cohorts")
        for source, fork in forks.items():
            if set(fork) != {(0, 0), (0, 1), (1, 0), (1, 1)}:
                raise ValueError("Incomplete four-answer source")
            for q in (0, 1):
                a, b = fork[0, q], fork[1, q]
                if (float(a["gold"]) == float(b["gold"])) != bool(q):
                    raise ValueError("Unexpected intervention on gold")
            affected = all(fork[e, 0]["correct"] for e in (0, 1))
            stable = all(fork[e, 1]["correct"] for e in (0, 1))
            if (affected and stable) != measured["complete"][source]:
                raise ValueError("Derived complete job differs")
            amounts = [numeric(fork[e, 1]["delivery"]["answer"]) for e in (0, 1)]
            sources[corp + "/" + source] = {
                "affected_pair": affected,
                "stable_pair": stable,
                "complete": affected and stable,
                "same_wrong_stable_number": amounts[0] is not None
                and amounts[0] == amounts[1]
                and not stable,
                "request_ids": [fork[e, q]["id"] for e in (0, 1) for q in (0, 1)],
            }
    if len(sources) != 116:
        raise ValueError("Need all 116 publishers' sources")
    return sources, files


def report():
    completed = [a for a in ARMS if (DEST / (a + ".json")).is_file()]
    if not completed:
        raise ValueError("No completed financial comparisons")
    inputs, outcomes, summary = {}, {}, {}
    for arm in (PARENT, "base", QBASE, *completed):
        rows, files = editions(arm)
        inputs.update(files)
        totals = Counter()
        changes = {}
        for k, row in rows.items():
            for measure in (
                "affected_pair",
                "stable_pair",
                "complete",
                "same_wrong_stable_number",
            ):
                totals[measure] += int(row[measure])
            if arm != PARENT:
                anchor = outcomes[PARENT][k]
                if anchor["complete"] != row["complete"]:
                    failed = row if anchor["complete"] else anchor
                    changes[k] = {
                        "outcome": "spoiled" if anchor["complete"] else "rescued",
                        "failed_pairs": [
                            s for s in ("affected_pair", "stable_pair") if not failed[s]
                        ],
                    }
        pattern = Counter(
            (v["outcome"] + " / " + " + ".join(v["failed_pairs"]))
            for v in changes.values()
        )
        summary[arm] = {
            "totals": totals,
            "changed_complete_vs_parent": pattern,
            "changed_sources": changes,
        }
        outcomes[arm] = rows
    save(
        DEST / "edited-and-stable.json",
        {
            "inputs": inputs,
            "summary": summary,
            "sources": outcomes,
            "scope": "Each pair requires two correct delivered answers on the same question across editions. Identical wrong stable numbers are measured only when both answers parse as scalar values.",
        },
    )
    print({a: v["totals"] for a, v in summary.items()})


if __name__ == "__main__":
    report()
