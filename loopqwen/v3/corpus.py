"""Corpus construction and the frozen v3 splits.

Splits are decided **before** fitting and never revisited. A split unit is a
*structural group*, not a seed: relabellings, reordered renderings and
original/edited pairs of the same underlying case always land on the same side.

Two whole template families are held out of fitting:

* routing — ``ring``
* ledger — ``discount``

so a win cannot come from memorising one graph or program shape. Held-out
template cases are only scored on the separate generalisation cohort.

Four- and six-transition instances never enter the fit.
"""

from __future__ import annotations

import random
from pathlib import Path

from loopqwen.io import read, save
from loopqwen.v3 import render, worlds

TRAIN_TEMPLATES = {
    "routing": ("chain", "hub", "mesh"),
    "ledger": ("flat", "transfer"),
}
HOLDOUT_TEMPLATES = {
    "routing": ("ring",),
    "ledger": ("discount",),
}
FIT_DEPTHS = (1, 2, 3)
SPLIT_SEED = 3101


def _wl_signature(instance):
    """Relabelling-invariant structural signature for a routing graph.

    The start node is deliberately excluded so that a changed-start pair can never
    be split across cohorts.
    """
    nodes = len(instance["nodes"])
    outgoing = [[] for _ in range(nodes)]
    for edge in instance["edges"]:
        outgoing[edge["from"]].append((edge["on"], edge["to"]))
    signature = ["" for _ in range(nodes)]
    for _round in range(3):
        signature = [
            worlds.stable(
                sorted((on, signature[to]) for on, to in outgoing[node])
            )
            for node in range(nodes)
        ]
    return worlds.stable({"template": instance["template"], "wl": sorted(signature)})


def structural_group(case):
    if case["family"] == "routing":
        return _wl_signature(case["instance"])
    kinds = tuple(move["kind"] for move in case["instance"]["moves"])
    return worlds.stable(
        {"template": case["instance"]["template"], "program": kinds}
    )


def item(case, *, style="work_order", cohort="fit", pair=None):
    instance = case["instance"]
    body = {
        "id": worlds.stable(
            {"lineage": case["lineage"], "style": style, "cohort": cohort,
             "pair": pair}
        )[:20],
        "family": case["family"],
        "lineage": case["lineage"],
        "template": case["template"],
        "transitions": case["transitions"],
        "style": style,
        "cohort": cohort,
        "group": pair or structural_group(case),
        "pair": pair,
        "prompt": render.prompt(instance, style),
        "answer": render.answer(case),
        "fields": render.fields(case),
        "endpoint": case["endpoint"],
        "instance": instance,
    }
    return body


def _cases(family, transitions, count, seed, templates):
    return worlds.generate(
        family, count, seed=seed, transitions=transitions, templates=templates
    )


def _edit_ledger(case, rng):
    """One field changed, everything else identical."""
    import copy

    edited = copy.deepcopy(case)
    instance = edited["instance"]
    mode = rng.choice(("price", "stock", "value"))
    slot = rng.randrange(3)
    if mode == "price":
        instance["items"][slot]["price"] = rng.randint(2, 6)
    elif mode == "stock":
        instance["items"][slot]["stock"] = rng.randint(0, 5)
    else:
        movable = [m for m in instance["moves"] if "value" in m]
        if not movable:
            return None
        target = rng.choice(movable)
        if target["kind"] in ("line_discount",):
            target["value"] = rng.choice((10, 20))
        elif target["kind"] == "total_discount":
            target["value"] = rng.choice(worlds.DISCOUNT_PCTS)
        elif target["kind"] == "total_fee":
            target["value"] = rng.choice(worlds.FEE_PCTS)
        else:
            target["value"] = max(1, min(3, target["value"] + rng.choice((-1, 1))))
    result = worlds.cross(instance)
    if not result["ok"]:
        return None
    if result["endpoint"] == case["endpoint"] and mode != "value":
        return None
    edited["states"] = result["states"]
    edited["endpoint"] = result["endpoint"]
    edited["lineage"] = worlds.lineage_of(instance)
    edited["transitions"] = len(instance["moves"])
    return edited


TRAIN_CUT = 70
DEV_CUT = 82


def bucket(group):
    """Deterministic 0-99 bucket from a structural group hash."""
    return int(worlds.stable(group)[:8], 16) % 100


def _edit_ledger(case, rng):
    """One value changed, every operation and starting line otherwise identical."""
    import copy

    for _attempt in range(40):
        edited = copy.deepcopy(case)
        instance = edited["instance"]
        mode = rng.choice(("price", "stock", "value"))
        slot = rng.randrange(3)
        if mode == "price":
            instance["items"][slot]["price"] = rng.randint(2, 7)
        elif mode == "stock":
            instance["items"][slot]["stock"] = rng.randint(0, 5)
        else:
            movable = [m for m in instance["moves"] if "value" in m]
            if not movable:
                continue
            target = rng.choice(movable)
            if target["kind"] == "line_discount":
                target["value"] = rng.choice((10, 20, 25))
            elif target["kind"] == "total_discount":
                target["value"] = rng.choice(worlds.DISCOUNT_PCTS)
            elif target["kind"] == "total_fee":
                target["value"] = rng.choice(worlds.FEE_PCTS)
            else:
                target["value"] = max(1, min(4, target["value"] + rng.choice((-1, 1))))
        result = worlds.cross(instance)
        if not result["ok"]:
            continue
        if result["endpoint"] == case["endpoint"]:
            continue
        edited["states"] = result["states"]
        edited["endpoint"] = result["endpoint"]
        edited["lineage"] = worlds.lineage_of(instance)
        edited["transitions"] = len(instance["moves"])
        return edited
    return None


def _stratify(rows, total, depths, rng):
    """Take an equal share from each transition depth, then top up."""
    share = total // len(depths)
    chosen = []
    for depth in depths:
        layer = [(c, g) for c, g in rows if c["transitions"] == depth]
        rng.shuffle(layer)
        chosen.extend(layer[:share])
    if len(chosen) < total:
        rest = [row for row in rows if row not in chosen]
        rng.shuffle(rest)
        chosen.extend(rest[: total - len(chosen)])
    return chosen[:total]


def _pool(family, depth, size, seed):
    templates = TRAIN_TEMPLATES[family] + HOLDOUT_TEMPLATES[family]
    return worlds.generate(
        family, size, seed=seed, transitions=depth, templates=templates
    )


def build(seed=SPLIT_SEED, per_family=2000, dev_per_family=240, locked_per_family=300):
    rng = random.Random(f"{seed}:corpus")
    corpus = {"train": [], "dev": [], "locked": [], "holdout": []}
    size = max(3600, per_family * 3)

    for family in worlds.FAMILIES:
        train, dev, locked, holdout = [], [], [], []
        seen = set()
        for depth in (1, 2, 3, 6):
            for case in _pool(family, depth, size, f"{seed}:{depth}"):
                if case["lineage"] in seen:
                    continue
                seen.add(case["lineage"])
                group = structural_group(case)
                held = case["template"] in HOLDOUT_TEMPLATES[family]
                slot = bucket(group)
                if held:
                    if depth == 3:
                        holdout.append((case, group))
                    continue
                if slot < TRAIN_CUT and depth in FIT_DEPTHS:
                    train.append((case, group))
                elif slot < DEV_CUT and depth in FIT_DEPTHS:
                    dev.append((case, group))
                else:
                    locked.append((case, group))

        train = _stratify(train, per_family, (1, 2, 3), rng)
        dev = _stratify(dev, dev_per_family, (1, 2, 3), rng)
        corpus["train"].extend(item(c, style="work_order") for c, _ in train)
        corpus["dev"].extend(item(c, cohort="dev") for c, _ in dev)

        for depth in (3, 6):
            chosen = [(c, g) for c, g in locked if c["transitions"] == depth]
            corpus["locked"].extend(
                item(c, cohort=f"locked-depth{depth}")
                for c, _ in chosen[:locked_per_family]
            )
        corpus["holdout"].extend(
            item(c, cohort="holdout") for c, _ in holdout[:locked_per_family]
        )

        natural = [(c, g) for c, g in locked if c["transitions"] == 3]
        corpus["locked"].extend(
            item(c, style="chatty", cohort="locked-natural")
            for c, _ in natural[: max(1, locked_per_family // 4)]
        )
        corpus["locked"].extend(
            item(c, cohort="locked-carry")
            for c, _ in natural[
                max(1, locked_per_family // 4) : max(1, locked_per_family // 2)
            ]
        )

        # presentation-only siblings: same group, same split, permuted evidence
        for case, _group in train[: max(1, per_family // 8)]:
            shuffled = worlds.reorder(case["instance"], rng)
            variant = dict(case)
            variant["instance"] = shuffled
            corpus["train"].append(
                item(variant, style="work_order")
            )

    # ---- ledger original/edited pairs from the locked bucket only
    for index in range(80):
        pool = [
            (c, g)
            for c, g in [(c, structural_group(c)) for c in _pool(
                "ledger", 3, 40, f"{seed}:pair:{index}"
            )]
            if bucket(g) >= DEV_CUT
        ]
        if not pool:
            continue
        case, group = pool[0]
        edited = _edit_ledger(case, rng)
        if edited is None:
            continue
        assert structural_group(edited) == group
        pair = worlds.stable({"pair": case["lineage"], "index": index})
        corpus["locked"].append(item(case, cohort="locked-pair", pair=pair))
        corpus["locked"].append(item(edited, cohort="locked-pair", pair=pair))

    return corpus


def manuscript(corpus):
    """A compact, hashable description of exactly which items are in each cohort."""
    from loopqwen.v3 import worlds as _worlds

    cohorts = {}
    for name, rows in corpus.items():
        cohorts[name] = {
            "items": len(rows),
            "unique_lineages": len({row["lineage"] for row in rows}),
            "unique_groups": len({row["group"] for row in rows}),
            "by_family": {
                family: sum(1 for row in rows if row["family"] == family)
                for family in _worlds.FAMILIES
            },
            "by_transitions": {
                str(depth): sum(1 for row in rows if row["transitions"] == depth)
                for depth in range(1, _worlds.MAX_TRANSITIONS + 1)
            },
            "by_style": {
                style: sum(1 for row in rows if row["style"] == style)
                for style in render.STYLES + ("chatty",)
            },
            "digest": _worlds.stable(sorted(row["id"] for row in rows)),
        }
    overlap = set()
    train_groups = {row["group"] for row in corpus["train"]}
    for name in ("dev", "locked", "holdout"):
        overlap |= train_groups & {row["group"] for row in corpus[name]}
    return {
        "cohorts": cohorts,
        "train_groups_overlapping_eval": len(overlap),
        "train_templates": TRAIN_TEMPLATES,
        "holdout_templates": HOLDOUT_TEMPLATES,
        "fit_depths": list(FIT_DEPTHS),
    }


def write(corpus, directory, seed=SPLIT_SEED):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("train", "dev", "locked", "holdout"):
        save(directory / f"{name}.json", corpus[name])
    body = manuscript(corpus)
    body["seed"] = seed
    save(directory / "splits.json", body)
    return body


def load(directory, name):
    return read(Path(directory) / f"{name}.json")
