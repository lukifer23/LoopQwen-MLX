"""Compare free conflict answers with candidate scoring and gold-prefixed digit choices."""

from collections import Counter
from statistics import median
from scripts.paired_successor_data import OUT
from scripts.native_handoff import OUT as ARCHIVE
from loopqwen.io import read, save


def main():
    neither = preferred = 0
    for p in (ARCHIVE / "groups").glob("*.json"):
        g = read(p)
        if g["n"] != 6:
            continue
        for r in g["rows"]:
            if (r["reader"], r["query"], r["condition"]) != ("tuned", 0, "conflict"):
                continue
            s = r["forced_logp"]
            own = r["gold"]
            donor = next(t for t in s if t != own)
            if r["prediction"]["answer"] not in (own, donor):
                neither += 1
                preferred += s[donor] > s[own]
    rs = [read(p) for p in sorted((OUT / "conflict").glob("*.json"))]
    assert len(rs) == 16 and (neither, preferred) == (39, 39)
    counts = Counter()
    digit = Counter()
    rank = []
    for r in rs:
        a = r["free"]["answer"]
        source = (
            "gdn"
            if a == r["donor"]
            else "kv"
            if a == r["kv"]
            else "other_live"
            if a in r["other"]
            else "third"
            if a
            else "malformed"
        )
        counts[source] += 1
        if source not in ("kv", "gdn"):
            counts["neither_donor_preferred"] += (
                r["scores"][r["donor"]] > r["scores"][r["kv"]]
            )
            rank.append(r["rank_in_subset"])
        # An unparseable output cannot locate the first wrong digit under the strict grammar.
        free_index = r["free_first_difference_donor"] if a else "malformed"
        digit[str(free_index) + "/" + str(r["donor_teacher"]["first_wrong"])] += 1
    save(
        OUT / "conflict-result.json",
        dict(
            archived_neither=neither,
            archived_neither_prefers_donor=preferred,
            new_counts=dict(counts),
            donor_vs_kv=sum(r["scores"][r["donor"]] > r["scores"][r["kv"]] for r in rs),
            searched=sorted({r["searched"] for r in rs}),
            legal=9000,
            donor_ranks=[r["rank_in_subset"] for r in rs],
            neither_donor_ranks=rank,
            first_difference_free_vs_teacher=dict(digit),
            rank_scope="Only among fixed unrelated codes plus both sources and all other live units; no absolute rank claim.",
        ),
    )


if __name__ == "__main__":
    main()
