"""Build corrected and preserved decision targets from whole, genuinely generated work prefixes."""

import json
import re
from collections import Counter, defaultdict, deque
from decimal import Decimal
from hashlib import sha256

from mlx_lm.tokenizer_utils import load

from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_material import DATA, OUT, ROOT, lines
from scripts.generalist_mine import judgment


def stable(value):
    return sha256(value.encode()).hexdigest()


def canonical(family, visible, gold):
    text = visible.replace("**", "").strip().rstrip(".").strip()
    if family == "grounded-inference":
        return text.lower()
    if family == "explained-science":
        return re.fullmatch(r"(?:[Aa]nswer\s*:\s*)?\(?([A-H])\)?", text)[1]
    text = text.rsplit("=", 1)[-1].strip()
    match = re.fullmatch(
        r"\$?\s*([+-]?(?:\d[\d,]*(?:\.\d*)?|\.\d+))\s*(%|percent|thousand|million|billion)?",
        text,
        re.IGNORECASE,
    )
    if not match:
        raise ValueError(f"Uncertified numeric spelling: {visible!r}")
    value = Decimal(match[1].replace(",", ""))
    amount = format(value.normalize(), "f") if value else "0"
    unit = (match[2] or "").lower()
    return (
        ("$" if gold.startswith("$") else "")
        + amount
        + ("%" if unit in ("percent", "%") else " " + unit if unit else "")
    )


def interlace(buckets):
    streams = [
        deque(sorted(rows, key=lambda row: stable("revision/21/" + row["id"])))
        for _, rows in sorted(buckets.items())
    ]
    while streams:
        for rows in streams:
            yield rows.popleft()
        streams = [rows for rows in streams if rows]


def build():
    pairfile = DATA / "verified-seed-pairs.json"
    meta = read(OUT / "seed-proposals.json")
    if not meta["training_eligible"] or digest(pairfile) != meta["data_sha256"]:
        raise ValueError(
            "The frozen disagreement acquisition did not qualify or changed"
        )
    source = DATA / "seed-proposals.json"
    trajectories = DATA / "trajectory.jsonl"
    pin = read(ROOT / "trajectory-data.json")
    if (
        digest(source) != meta["cohort"]["sha256"]
        or digest(trajectories) != pin["sha256"]
    ):
        raise ValueError("Training-only cohort changed")
    cases = {r["id"]: r for r in read(source)}
    pairs = read(pairfile)
    if len(pairs) != meta["pairs"] or len({r["group"] for r in pairs}) != len(pairs):
        raise ValueError("Duplicate or incomplete certified pairs")
    buckets = defaultdict(list)
    for r in pairs:
        buckets[(r["family"], r["chosen_from"])].append(r)
    sample = list(interlace(buckets))[:512]
    tok = load(local_snapshot())
    repairs = []
    for role in ("chosen", "rejected"):
        for r in sample:
            original = cases[r["id"]]
            family = r["family"]
            if r["p"] != original["prompt_ids"] or (r["group"], family) != (
                original["group"],
                original["family"],
            ):
                raise ValueError(r["id"])
            good = canonical(family, original["gold"], original["gold"])
            bad = canonical(family, r["rejected_visible"], original["gold"])
            if (
                judgment(family, r["chosen_visible"], original["gold"]) is not True
                or judgment(family, good, original["gold"]) is not True
                or judgment(family, bad, original["gold"]) is not False
            ):
                raise ValueError("Canonical spelling changed the verified outcome")
            choices = [
                tok.encode("\n\n" + text + "<|im_end|>", add_special_tokens=False)
                for text in (good, bad)
            ]
            first = next(j for j, (g, b) in enumerate(zip(*choices)) if g != b)
            ids = r[role]
            if ids.count(248069) != 1 or ids[-1] != 248046:
                raise ValueError("Ambiguous generated work boundary")
            prefix = ids[: ids.index(248069) + 1]
            if tok.decode(ids[len(prefix) : -1]).strip() != r[role + "_visible"]:
                raise ValueError("Saved work and visible answer disagree")
            repairs.append(
                {
                    "family": family,
                    "source_id": r["group"],
                    "pair_id": r["id"],
                    "proposal": role,
                    "donor": r[role + "_from"],
                    "prompt_hash": stable(r["id"] + "/" + role),
                    "p": r["p"] + prefix,
                    "a": choices[0],
                    "competing_token": choices[1][first],
                    "difference_at": first,
                    "correct_value": good,
                    "wrong_value": bad,
                }
            )
    distinct_contexts = {}
    for row in repairs:
        key = (row["pair_id"], tuple(row["p"]))
        if key not in distinct_contexts:
            distinct_contexts[key] = row
            continue
        first = distinct_contexts[key]
        if first["a"] != row["a"] or first["competing_token"] != row["competing_token"]:
            raise ValueError("Identical prefix has inconsistent labels")
        first["proposal"] = "shared"
        first["donor"] = [first["donor"], row["donor"]]
        first["prompt_hash"] = stable(row["pair_id"] + "/shared")
    observed_prefixes = len(repairs)
    repairs = list(distinct_contexts.values())
    natural = defaultdict(list)
    for row in lines(trajectories):
        natural[row["family"]].append(dict(row, id=row["prompt_hash"]))
    anchors = iter(interlace(natural))
    total = 2048
    rows = []
    for i in range(total):
        n = i * len(repairs) // total
        if (i + 1) * len(repairs) // total > n:
            rows.append(repairs[n])
        else:
            row = dict(next(anchors))
            row.pop("id")
            rows.append(row)
    if len({r["prompt_hash"] for r in rows}) != total:
        raise ValueError("Duplicate enrolled training rows")
    if len({(tuple(r["p"]), tuple(r["a"])) for r in rows}) != total:
        raise ValueError("Duplicate token-level input/target pair")
    target = DATA / "verified-revision.jsonl"
    temp = target.with_suffix(".jsonl.tmp")
    with temp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    temp.replace(target)
    stats = defaultdict(Counter)
    for r in rows:
        key = r.get("proposal", "rehearsal")
        stats[key][r["family"]] += 1
    within = {
        k: len({r["source_id"] for r in rows if r["family"] == k})
        for k in sorted({r["family"] for r in rows})
    }
    save(
        ROOT / "verified-revision-data.json",
        {
            "sha256": digest(target),
            "design": digest(ROOT / "verified-revision.md"),
            "rehearsal_source": pin["rehearsal_source"],
            "anchor_corpus": pin["sha256"],
            "verified_pairs": meta["data_sha256"],
            "selected_pairs": len(sample),
            "observed_actor_prefixes": observed_prefixes,
            "distinct_training_contexts": len(repairs),
            "updates": total,
            "role_by_family": stats,
            "distinct_source_ids_within_family": within,
            "correct_answer_tokens_on_proposals": sum(len(r["a"]) for r in repairs),
            "max_sequence": max(len(r["p"]) + len(r["a"]) for r in rows),
        },
    )
    print(len(sample), len(repairs), total - len(repairs), digest(target))


if __name__ == "__main__":
    build()
