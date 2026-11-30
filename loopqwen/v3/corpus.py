"""Corpus construction and the frozen v3 splits (corrected identities).

Five different things are kept apart, each with its own field:

``lineage``
    the underlying *case*: world plus its full operation program. Two rows with the
    same lineage are the same case. This is the registered bootstrap unit.
``world``
    the world without its program (graph and start, or starting ledger lines).
``group``
    the structural group (template plus structural signature). The *split* unit and
    the cluster unit of the group-aware analysis. Never replaced by anything else.
``pair``
    a counterfactual pair id, or ``None``. A pair is two cases of one group whose
    independently verified answers differ.
``effective``
    a hash of the exact prompt text(s) the model sees. Two rows with the same
    effective hash are the same presentation, whatever else differs.

``id`` is a hash of all of them, and the builder refuses an alias.

Splits are decided before fitting. Whole template families are held out of fitting:
routing ``ring``, ledger ``discount``. Four- and six-transition instances never enter
the fit.
"""

from __future__ import annotations

import copy
import random
from pathlib import Path

from loopqwen.io import read, save
from loopqwen.v3 import render, worlds

TRAIN_TEMPLATES = {"routing": ("chain", "hub", "mesh"), "ledger": ("flat", "transfer")}
HOLDOUT_TEMPLATES = {"routing": ("ring",), "ledger": ("discount",)}
FIT_DEPTHS = (1, 2, 3)
SPLIT_SEED = 3101
TRAIN_CUT = 70
DEV_CUT = 82
CARRY_PER_FAMILY = 600          # training split episodes per family
PAIRS = 60
NATURAL = 75
CARRY_EVAL = 75
DEV_CARRY = 40


class CorpusError(RuntimeError):
    pass


def _wl_signature(instance):
    """Relabelling-invariant structural signature for a routing graph (start excluded)."""
    nodes = len(instance["nodes"])
    outgoing = [[] for _ in range(nodes)]
    for edge in instance["edges"]:
        outgoing[edge["from"]].append((edge["on"], edge["to"]))
    signature = ["" for _ in range(nodes)]
    for _round in range(3):
        signature = [
            worlds.stable(sorted((on, signature[to]) for on, to in outgoing[node]))
            for node in range(nodes)
        ]
    return worlds.stable({"template": instance["template"], "wl": sorted(signature)})


def structural_group(case):
    if case["family"] == "routing":
        return _wl_signature(case["instance"])
    kinds = tuple(move["kind"] for move in case["instance"]["moves"])
    return worlds.stable({"template": case["instance"]["template"], "program": kinds})


def bucket(group):
    return int(worlds.stable(group)[:8], 16) % 100


def effective(*texts):
    return worlds.stable(list(texts))


def item(case, *, style="work_order", cohort="fit", pair=None, role=None, split=None,
         donor=None):
    """One scored/trained row. ``split`` (carry) is the number of prefix transitions."""
    instance = case["instance"]
    if split is not None:
        prefix = render.carry_prefix(instance, split)
        suffix = render.carry_suffix(instance, split)
        prompt = suffix
        eff = effective(prefix, suffix)
    else:
        prefix = suffix = None
        prompt = render.prompt(instance, style)
        eff = effective(prompt)
    answer = render.answer(case)
    lineage = worlds.lineage_of(instance)
    group = structural_group(case)
    ident = worlds.stable({
        "lineage": lineage, "effective": eff, "cohort": cohort, "style": style,
        "pair": pair, "role": role, "split": split,
    })[:20]
    body = {
        "id": ident,
        "family": case["family"],
        "lineage": lineage,
        "world": worlds.world_of(instance),
        "group": group,
        "pair": pair,
        "role": role,
        "effective": eff,
        "template": case["template"],
        "transitions": case["transitions"],
        "style": style,
        "cohort": cohort,
        "prompt": prompt,
        "answer": answer,
        "fields": render.fields(case),
        "endpoint": case["endpoint"],
        "instance": instance,
    }
    if split is not None:
        body.update({
            "split": split,
            "prefix_prompt": prefix,
            "suffix_prompt": suffix,
            "prefix_steps": split,
            "suffix_steps": case["transitions"] - split,
        })
    if style == "natural":
        body["reference_sentence"] = render.natural_gold(instance, case["endpoint"])
    if donor is not None:
        body["donor"] = donor
    return body


# ------------------------------------------------------------------ edits
def _checked(case, instance):
    result = worlds.cross(instance)
    if not result["ok"]:
        return None
    edited = copy.deepcopy(case)
    edited["instance"] = instance
    edited["states"] = result["states"]
    edited["endpoint"] = result["endpoint"]
    edited["lineage"] = worlds.lineage_of(instance)
    edited["transitions"] = len(instance["moves"])
    return edited


def edit_ledger(case, rng):
    """One value changed. Returns ``(edited, description)`` or ``None``."""
    for _attempt in range(40):
        instance = copy.deepcopy(case["instance"])
        mode = rng.choice(("price", "stock", "value"))
        slot = rng.randrange(3)
        if mode == "price":
            instance["items"][slot]["price"] = rng.randint(2, 7)
            what = f"start price {slot}"
        elif mode == "stock":
            instance["items"][slot]["stock"] = rng.randint(0, 5)
            what = f"start stock {slot}"
        else:
            movable = [i for i, m in enumerate(instance["moves"]) if "value" in m]
            if not movable:
                continue
            at = rng.choice(movable)
            target = instance["moves"][at]
            if target["kind"] == "line_discount":
                target["value"] = rng.choice((10, 20, 25))
            elif target["kind"] == "total_discount":
                target["value"] = rng.choice(worlds.DISCOUNT_PCTS)
            elif target["kind"] == "total_fee":
                target["value"] = rng.choice(worlds.FEE_PCTS)
            else:
                target["value"] = max(1, min(4, target["value"] + rng.choice((-1, 1))))
            what = f"operation {at + 1} value"
        if instance == case["instance"]:
            continue
        edited = _checked(case, instance)
        if edited is None:
            continue
        if render.answer(edited) == render.answer(case):
            continue
        return edited, what
    return None


def verified_change(a, b):
    """Independent confirmation that two cases have different answers."""
    ra, rb = worlds.execute(a["instance"]), worlds.execute_alt(b["instance"])
    rb2, ra2 = worlds.execute(b["instance"]), worlds.execute_alt(a["instance"])
    return (
        ra["ok"] and rb["ok"] and rb2["ok"] and ra2["ok"]
        and ra["endpoint"] == ra2["endpoint"] and rb["endpoint"] == rb2["endpoint"]
        and ra["endpoint"] != rb["endpoint"]
        and render.answer(a) != render.answer(b)
    )


def edit_prefix(case, j, rng):
    """Change exactly one consequential prefix fact; the suffix text is untouched."""
    inst = case["instance"]
    options = []
    if inst["family"] == "routing":
        for node in range(len(inst["nodes"])):
            if node != inst["start"]:
                options.append(("start", node))
        for i in range(j):
            for cond in range(4):
                if cond != inst["moves"][i]:
                    options.append((i, cond))
    else:
        for slot in range(3):
            options += [("price", slot, v) for v in range(2, 8) if v != inst["items"][slot]["price"]]
            options += [("stock", slot, v) for v in range(0, 6) if v != inst["items"][slot]["stock"]]
        for i in range(j):
            m = inst["moves"][i]
            if "value" in m:
                options += [("op", i, v) for v in range(1, 4) if v != m["value"]] if m["kind"] in (
                    "receive", "ship", "transfer") else []
                if m["kind"] == "reprice":
                    options += [("op", i, v) for v in range(2, 7) if v != m["value"]]
                if m["kind"] == "line_discount":
                    options += [("op", i, v) for v in (10, 20, 25) if v != m["value"]]
                if m["kind"] == "total_discount":
                    options += [("op", i, v) for v in worlds.DISCOUNT_PCTS if v != m["value"]]
                if m["kind"] == "total_fee":
                    options += [("op", i, v) for v in worlds.FEE_PCTS if v != m["value"]]
    rng.shuffle(options)
    suffix = render.carry_suffix(inst, j)
    for option in options[:60]:
        edited = copy.deepcopy(inst)
        if inst["family"] == "routing":
            if option[0] == "start":
                edited["start"] = option[1]
            else:
                edited["moves"][option[0]] = option[1]
        else:
            if option[0] in ("price", "stock"):
                edited["items"][option[1]][option[0]] = option[2]
            else:
                edited["moves"][option[1]]["value"] = option[2]
        twin = _checked(case, edited)
        if twin is None or render.carry_suffix(edited, j) != suffix:
            continue
        if not verified_change(case, twin):
            continue
        if twin["states"][j - 1] == case["states"][j - 1]:
            continue          # the predicted prefix state must actually differ
        return twin, str(option)
    return None


def donor_record(twin, j, edit):
    return {
        "prefix_prompt": render.carry_prefix(twin["instance"], j),
        "answer": render.answer(twin),
        "endpoint": twin["endpoint"],
        "state_fields": render.fields(twin)[j - 1],
        "fields": render.fields(twin),
        "lineage": twin["lineage"],
        "edit": edit,
    }


# ------------------------------------------------------------------ pools
def _pool(family, depth, size, seed):
    templates = TRAIN_TEMPLATES[family] + HOLDOUT_TEMPLATES[family]
    return worlds.generate(family, size, seed=seed, transitions=depth, templates=templates)


def _stratify(rows, total, depths, rng):
    share = total // len(depths)
    chosen = []
    for depth in depths:
        layer = [c for c in rows if c["transitions"] == depth]
        rng.shuffle(layer)
        chosen.extend(layer[:share])
    if len(chosen) < total:
        taken = {c["lineage"] for c in chosen}
        rest = [c for c in rows if c["lineage"] not in taken]
        rng.shuffle(rest)
        chosen.extend(rest[: total - len(chosen)])
    return chosen[:total]


def _split_point(case):
    return 1 + int(case["lineage"][:4], 16) % (case["transitions"] - 1)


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
                if case["template"] in HOLDOUT_TEMPLATES[family]:
                    if depth == 3:
                        holdout.append(case)
                    continue
                slot = bucket(group)
                if slot < TRAIN_CUT and depth in FIT_DEPTHS:
                    train.append(case)
                elif slot < DEV_CUT and depth in FIT_DEPTHS:
                    dev.append(case)
                elif slot >= DEV_CUT:
                    locked.append(case)

        train = _stratify(train, per_family, (1, 2, 3), rng)
        dev = _stratify(dev, dev_per_family, (1, 2, 3), rng)
        corpus["train"].extend(item(c, cohort="train") for c in train)
        corpus["dev"].extend(item(c, cohort="dev") for c in dev)

        # presentation siblings: a genuinely different rendering of the same case
        added = 0
        for case in train[: max(1, per_family // 8)]:
            if family == "routing":
                shuffled = worlds.reorder(case["instance"], rng)
                if shuffled is None:
                    continue
                variant = dict(case)
                variant["instance"] = shuffled
                row = item(variant, cohort="train", role="presentation")
            else:
                row = item(case, style="compact", cohort="train", role="presentation")
            original = item(case, cohort="train")
            if row["effective"] == original["effective"]:
                continue
            corpus["train"].append(row)
            added += 1

        # training split episodes (carry): two or three transitions, split inside
        pool = [c for c in train if c["transitions"] >= 2]
        rng.shuffle(pool)
        for case in pool[:CARRY_PER_FAMILY]:
            corpus["train"].append(
                item(case, style="carry", cohort="train-carry", split=_split_point(case))
            )

        # development carry panel (own cases, never in train)
        spare = [
            c for c in _pool(family, 3, 24000, f"{seed}:devcarry")
            if c["template"] in TRAIN_TEMPLATES[family]
            and TRAIN_CUT <= bucket(structural_group(c)) < DEV_CUT
            and c["lineage"] not in seen
        ]
        made = 0
        for case in spare:
            j = _split_point(case)
            twin = edit_prefix(case, j, rng)
            if twin is None:
                continue
            corpus["dev"].append(item(
                case, style="carry", cohort="dev-carry", split=j,
                donor=donor_record(twin[0], j, twin[1])))
            made += 1
            if made >= DEV_CARRY:
                break

        # locked panels: disjoint cases, drawn once in a fixed order
        used = set()

        def draw(depth, count):
            out = []
            for case in locked:
                if case["transitions"] != depth or case["lineage"] in used:
                    continue
                out.append(case)
                used.add(case["lineage"])
                if len(out) >= count:
                    break
            return out

        for depth in (3, 6):
            corpus["locked"].extend(
                item(c, cohort=f"locked-depth{depth}") for c in draw(depth, locked_per_family)
            )
        corpus["holdout"].extend(item(c, cohort="holdout") for c in holdout[:locked_per_family])
        corpus["locked"].extend(
            item(c, style="natural", cohort="locked-natural") for c in draw(3, NATURAL)
        )
        made = 0
        carry_pool = [
            c for c in _pool(family, 3, 24000, f"{seed}:lockedcarry")
            if c["template"] in TRAIN_TEMPLATES[family]
            and bucket(structural_group(c)) >= DEV_CUT
            and c["lineage"] not in seen
        ]
        for case in carry_pool:
            j = _split_point(case)
            twin = edit_prefix(case, j, rng)
            if twin is None:
                continue
            used.add(case["lineage"])
            corpus["locked"].append(item(
                case, style="carry", cohort="locked-carry", split=j,
                donor=donor_record(twin[0], j, twin[1])))
            made += 1
            if made >= CARRY_EVAL:
                break
        if made < CARRY_EVAL:
            raise CorpusError(f"only {made} carry pairs for {family}")

    # ledger original/edited pairs: fresh locked-bucket cases, three transitions
    pool = [
        c for c in _pool("ledger", 3, 6000, f"{seed}:pairs")
        if c["template"] in TRAIN_TEMPLATES["ledger"] and bucket(structural_group(c)) >= DEV_CUT
    ]
    taken = {row["lineage"] for row in corpus["locked"]}
    made = 0
    for case in pool:
        if case["lineage"] in taken:
            continue
        found = edit_ledger(case, rng)
        if found is None:
            continue
        edited, what = found
        if structural_group(edited) != structural_group(case) or not verified_change(case, edited):
            continue
        pair = worlds.stable({"pair": case["lineage"], "edited": edited["lineage"]})[:16]
        corpus["locked"].append(item(case, cohort="locked-pair", pair=pair, role="original"))
        corpus["locked"].append(item(edited, cohort="locked-pair", pair=pair, role="edited"))
        taken.add(case["lineage"])
        made += 1
        if made >= PAIRS:
            break
    if made < PAIRS:
        raise CorpusError(f"only {made} ledger pairs")

    report = audit(corpus)
    if report["failures"]:
        raise CorpusError("; ".join(report["failures"]))
    return corpus


# ------------------------------------------------------------------ audit
def audit(corpus):
    """Identity and leakage checks at the group and the effective-example level."""
    failures = []
    rows = [(name, row) for name, body in corpus.items() for row in body]
    ids = [row["id"] for _, row in rows]
    if len(ids) != len(set(ids)):
        failures.append(f"{len(ids) - len(set(ids))} aliased row ids")
    # effective presentation: unique within a cohort name, and never shared across splits
    by_split = {}
    for name, row in rows:
        key = (row["cohort"], row["effective"], row.get("role"))
        by_split.setdefault(row["effective"], set()).add(name)
    shared = [e for e, names in by_split.items() if len(names) > 1]
    if shared:
        failures.append(f"{len(shared)} effective presentations cross splits")
    seen = {}
    for name, row in rows:
        k = (row["cohort"], row["effective"])
        if k in seen:
            failures.append(f"duplicate effective presentation in {row['cohort']}")
            break
        seen[k] = row["id"]
    # groups: training pool versus every evaluation split
    train_groups = {r["group"] for r in corpus["train"]}
    leaks = {}
    for name in ("dev", "locked", "holdout"):
        leaks[name] = len(train_groups & {r["group"] for r in corpus[name]})
    if any(leaks.values()):
        failures.append(f"group leak into evaluation {leaks}")
    # lineages: every case lives in exactly one panel (siblings of one case may share it
    # inside train; locked panels are disjoint by construction)
    panels = {}
    for name, row in rows:
        panels.setdefault(row["lineage"], set()).add(row["cohort"])
    cross = [
        l for l, c in panels.items()
        if len({x for x in c if not x.startswith("train")}) > 1
        or (any(x.startswith("train") for x in c) and any(not x.startswith("train") for x in c))
    ]
    if cross:
        failures.append(f"{len(cross)} lineages appear in more than one split or panel")
    worlds_train = {r["world"] for r in corpus["train"]}
    world_overlap = len(worlds_train & {r["world"] for n in ("dev", "locked", "holdout") for r in corpus[n]})
    # templates
    for row in corpus["train"]:
        if row["template"] in HOLDOUT_TEMPLATES[row["family"]]:
            failures.append("held-out template inside the fit")
            break
        if row["transitions"] not in FIT_DEPTHS:
            failures.append("non-fit depth inside the fit")
            break
    for row in corpus["holdout"]:
        if row["template"] not in HOLDOUT_TEMPLATES[row["family"]]:
            failures.append("holdout row outside the held-out templates")
            break
    # pairs
    pairs = {}
    for row in corpus["locked"]:
        if row["pair"]:
            pairs.setdefault(row["pair"], []).append(row)
    for pid, two in pairs.items():
        ok = len(two) == 2 and len({r["group"] for r in two}) == 1
        ok = ok and {r["role"] for r in two} == {"original", "edited"}
        ok = ok and len({r["answer"] for r in two}) == 2 and len({r["effective"] for r in two}) == 2
        if ok:
            a, b = two
            ok = worlds.execute(a["instance"])["endpoint"] != worlds.execute_alt(b["instance"])["endpoint"]
        if not ok:
            failures.append(f"pair {pid} is malformed")
            break
    # carry: identical suffix, different verified answers
    for name in ("locked", "dev"):
        for row in corpus[name]:
            if row.get("donor"):
                d = row["donor"]
                if d["answer"] == row["answer"] or d["prefix_prompt"] == row["prefix_prompt"]:
                    failures.append("carry donor does not differ")
                    break
    return {
        "failures": failures,
        "group_overlap": leaks,
        "world_overlap_train_eval": world_overlap,
    }


def manuscript(corpus):
    cohorts = {}
    for name, rows in corpus.items():
        panels = {}
        for row in rows:
            panels.setdefault(row["cohort"], []).append(row)
        cohorts[name] = {
            "items": len(rows),
            "unique_ids": len({r["id"] for r in rows}),
            "unique_lineages": len({r["lineage"] for r in rows}),
            "unique_groups": len({r["group"] for r in rows}),
            "unique_effective": len({r["effective"] for r in rows}),
            "panels": {
                panel: {
                    "items": len(body),
                    "lineages": len({r["lineage"] for r in body}),
                    "groups": len({r["group"] for r in body}),
                    "pairs": len({r["pair"] for r in body if r["pair"]}),
                    "by_family": {
                        f: {
                            "items": sum(1 for r in body if r["family"] == f),
                            "groups": len({r["group"] for r in body if r["family"] == f}),
                        }
                        for f in worlds.FAMILIES
                    },
                }
                for panel, body in sorted(panels.items())
            },
            "digest": worlds.stable(sorted(r["id"] for r in rows)),
        }
    report = audit(corpus)
    train_groups = {r["group"] for r in corpus["train"]}
    return {
        "cohorts": cohorts,
        "train_groups_overlapping_eval": sum(report["group_overlap"].values()),
        "audit": report,
        "train_templates": TRAIN_TEMPLATES,
        "holdout_templates": HOLDOUT_TEMPLATES,
        "fit_depths": list(FIT_DEPTHS),
        "train_groups": len(train_groups),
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
