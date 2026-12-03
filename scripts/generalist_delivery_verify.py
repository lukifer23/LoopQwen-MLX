"""Independently check author targets, the counted training evidence and source boundaries."""

import gzip
import json
from collections import Counter, defaultdict

from mlx_lm.tokenizer_utils import load

from loopqwen.identity import fingerprint as source_key
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.contrastive_world_material import REASON, SERVICES, TABLES
from scripts.generalist_delivery_data import HUMAN, PAIR_FAMILIES, PIN, SOURCE, TRAIN
from scripts.generalist_delivery_fit import FOLDER, positions
from scripts.generalist_material import EXT, lines


def unpack(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def verify():
    rows = list(lines(TRAIN))
    if digest(TRAIN) != read(PIN)["sha256"] or len(rows) != 2048:
        raise ValueError("Training data mismatch")
    tok = load(local_snapshot())
    authors = {
        r["tree"]: r["answer"] for r in read(HUMAN)["splits"]["train"]["selected"]
    }
    authors.update(
        {source_key(r): r["response"] for r in lines(EXT / "dolly/original.jsonl")}
    )
    source_pairs = {
        (r["group"], r["pair"], r["member"]): r
        for r in unpack(SOURCE / "training.json.gz")
        if r["group"] in PAIR_FAMILIES
    }
    supports = {}
    targets = Counter()
    answer_tokens = Counter()
    pairs = defaultdict(list)
    author_count = 0
    groups = defaultdict(set)
    originals = {w["id"]: w["context"] for w in unpack(TABLES / "training.json.gz")}
    backgrounds = {
        w["id"]: w["source_background"] for w in unpack(REASON / "training.json.gz")
    }
    services = {r["id"]: r["dialogue"] for r in unpack(SERVICES / "training.json.gz")}
    sibling = {
        source_key(p["ids"]): {services[k] for k in p["ids"]}
        for p in read(SERVICES / "paired-replies.json")["pairs"]
    }
    for row in rows:
        f, source = row["family"], row["source"]
        pos = positions(row)
        if (
            len(pos) != min(64, len(row["a"]))
            or sorted(set(pos)) != pos
            or pos[-1] != len(row["a"]) - 1
        ):
            raise ValueError("Invalid useful target accounting")
        targets[f] += len(pos)
        answer_tokens[f] += len(row["a"])
        if f not in (
            *PAIR_FAMILIES,
            "creative",
            "human-answer",
            "ideas-or-summary",
            "assistance",
        ):
            continue
        text = tok.decode(row["a"])
        if not text.startswith("\n</think>\n\n") or not text.endswith("<|im_end|>"):
            raise ValueError("Private work or incomplete reply in a new authored row")
        body = text.removeprefix("\n</think>\n\n").removesuffix("<|im_end|>")
        if f in PAIR_FAMILIES:
            r = source_pairs[f, source, row["member"]]
            reference = r["target"]["content"]
            if f == "full_rows":
                groups[f].add(originals[source])
            elif f == "qualitative":
                groups[f].add(backgrounds[source])
            else:
                groups[f].update(sibling[source])
            pairs[f, source].append(row)
        else:
            reference = authors[source].strip()
            author_count += 1
        if body != reference:
            raise ValueError(
                (
                    "Visible target differs from author text",
                    f,
                    source,
                    repr(body)[:120],
                    repr(reference)[:120],
                )
            )
    for pair in pairs.values():
        if len(pair) != 2:
            raise ValueError("Missing source member")
        for row, other in (pair, pair[::-1]):
            j = row["difference"]
            a, alt = row["a"], other["a"]
            if (
                a[:j] != alt[:j]
                or a[j] == alt[j]
                or row["other_token"] != alt[j]
                or j not in positions(row)
            ):
                raise ValueError("Wrong source-conditioned margin")
    held = unpack(SOURCE / "withheld.json.gz")
    held_groups = {
        "full_rows": {r["context"] for r in held["tables"]},
        "qualitative": {r["source_background"] for r in held["qualitative"]},
        "service_reply": {r["dialogue"] for pair in held["services"] for r in pair},
    }
    for f, seen in groups.items():
        if seen & held_groups[f]:
            raise ValueError("Training and evaluation source lineages overlap")
        supports[f] = {
            "training_lineages": len(seen),
            "held_source_lineages": len(held_groups[f]),
            "intersection": 0,
        }
    if len(pairs) != 384 or author_count != 512:
        raise ValueError("Missing paired evidence or authored work")
    save(
        FOLDER / "verified-training.json",
        {
            "training": digest(TRAIN),
            "positive_targets": targets,
            "all_response_positions": answer_tokens,
            "checked_authored_responses": author_count,
            "bidirectionally_checked_pairs": len(pairs),
            "source_lineages": supports,
            "additional_coefficient_by_arm": {"contrast": 0.25, "positive": 0},
        },
    )
    print(sum(targets.values()), author_count, len(pairs), supports)


if __name__ == "__main__":
    verify()
