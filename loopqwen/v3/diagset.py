"""Fresh v3.2 diagnostic sets (lineage ``d1``).

Two sets, each built from structural groups that appear in no earlier v3 panel
(train, dev, locked, holdout) and whose effective token sequences are distinct from
every earlier prompt:

``probe``   fact-readability set: routing worlds and order-dependent ledger worlds,
            each rendered several ways (compact, work order, held-out wording,
            reordered evidence), with matched single-fact edits and the gold character
            span of every literal fact (start node, three starting stocks, three prices).
``exec``    clean-interface execution cases (typed worlds, 1-3 step training programs,
            six-step and 7-8 step evaluation programs, counterfactual handoff cases).

The independent references create labels and verify edits. They never run a transition
on a model's behalf.
"""

from __future__ import annotations

import copy
import random
import re

from loopqwen.io import read
from loopqwen.v3 import corpus, render, worlds

STYLES = ("work_order", "compact", "chatty")
HELD_WORDING = "chatty"          # never used to fit a readout
SEEDS = {"probe": "d1-probe", "exec": "d1-exec"}


def prior_groups_and_effective(directory="checkpoints/loopqwen-v3/corpus"):
    groups, effective = set(), set()
    for name in ("train", "dev", "locked", "holdout"):
        for row in read(f"{directory}/{name}.json"):
            groups.add(row["group"])
            effective.add(row["effective"])
    return groups, effective


# ------------------------------------------------------------------ spans
def _spans(instance, style, text):
    """Character spans of every literal fact in a rendered prompt."""
    out = {}
    if instance["family"] == "routing":
        label = instance["nodes"][instance["start"]]
        m = re.search(r"(?:starts at station |Start: |enters at )(\w)\b", text)
        out["node"] = (m.start(1), m.end(1))
        return out
    names = worlds.item_names(instance)
    for i, item in enumerate(instance["items"]):
        n = re.escape(item["name"])
        if style == "work_order":
            m = re.search(rf"{n}: (\d+) on hand at \$(\d+) each", text)
        elif style == "compact":
            m = re.search(rf"{n} \| (\d+) \| (\d+)", text)
        else:
            m = re.search(rf"{n} is (\d+) at \$(\d+) apiece", text)
        out[f"stock{i}"] = (m.start(1), m.end(1))
        out[f"price{i}"] = (m.start(2), m.end(2))
    return out


def facts(instance):
    if instance["family"] == "routing":
        return {"node": instance["nodes"][instance["start"]]}
    f = {}
    for i, item in enumerate(instance["items"]):
        f[f"stock{i}"] = int(item["stock"])
        f[f"price{i}"] = int(item["price"])
    return f


def permute_ledger(instance, rng):
    """Reordered evidence: the same world with its starting lines in another order."""
    perm = list(range(3))
    for _ in range(20):
        rng.shuffle(perm)
        if perm != [0, 1, 2]:
            break
    inv = {old: new for new, old in enumerate(perm)}
    out = copy.deepcopy(instance)
    out["items"] = [instance["items"][old] for old in perm]
    for m in out["moves"]:
        if "item" in m:
            m["item"] = inv[m["item"]]
        if "to" in m:
            m["to"] = inv[m["to"]]
    out["query"] = inv.get(instance.get("query", 0), 0)
    return out


def render_variant(instance, style, tokenizer=None):
    prompt = render.prompt(instance, style)
    spans = _spans(instance, style, prompt)
    return prompt, spans


def single_edit(case, rng):
    """Matched counterfactual: exactly one starting fact changed."""
    inst = copy.deepcopy(case["instance"])
    if inst["family"] == "routing":
        options = [n for n in range(len(inst["nodes"])) if n != inst["start"]]
        for node in rng.sample(options, len(options)):
            edited = copy.deepcopy(inst)
            edited["start"] = node
            if worlds.execute(edited).get("ok"):
                return edited, "node"
        return None
    slot = rng.randrange(3)
    if rng.random() < 0.5:
        inst["items"][slot]["stock"] = (inst["items"][slot]["stock"] + rng.randint(1, 3)) % 6
        what = f"stock{slot}"
    else:
        inst["items"][slot]["price"] = 2 + (inst["items"][slot]["price"] - 2 + rng.randint(1, 3)) % 6
        what = f"price{slot}"
    return (inst, what) if worlds.execute(inst).get("ok") else None


def build_probe(per_family=240, seed=SEEDS["probe"], directory="checkpoints/loopqwen-v3/corpus"):
    """Worlds -> rendered rows. Splits are by structural group, never by world."""
    prior_groups, prior_eff = prior_groups_and_effective(directory)
    rng = random.Random(seed)
    rows, seen_groups_eff = [], set(prior_eff)
    for family in worlds.FAMILIES:
        pool = worlds.generate(family, per_family * 6, seed=seed, transitions=4 if family == "ledger" else 3,
                               templates=corpus.TRAIN_TEMPLATES[family])
        taken = 0
        for case in pool:
            group = corpus.structural_group(case)
            if group in prior_groups:
                continue
            edit = single_edit(case, rng)
            if edit is None:
                continue
            twin_inst, what = edit
            pair = worlds.stable({"w": case["lineage"], "e": what})[:12]
            variants = []
            for style in STYLES:
                variants.append((case["instance"], style, "orig", "original"))
                variants.append((twin_inst, style, "orig", "edited"))
            reordered = (worlds.reorder(case["instance"], rng) if family == "routing"
                         else permute_ledger(case["instance"], rng))
            if reordered is not None:
                variants.append((reordered, "work_order", "reordered", "original"))
            built = []
            for inst, style, kind, role in variants:
                prompt, spans = render_variant(inst, style)
                eff = corpus.effective(prompt)
                if eff in seen_groups_eff:
                    built = None
                    break
                built.append((inst, style, kind, role, prompt, spans, eff))
            if not built:
                continue
            for inst, style, kind, role, prompt, spans, eff in built:
                seen_groups_eff.add(eff)
                rows.append({
                    "family": family, "group": group, "world": worlds.world_of(inst),
                    "lineage": worlds.lineage_of(inst), "pair": pair, "role": role,
                    "style": style, "variant": kind, "edit": what, "prompt": prompt,
                    "spans": spans, "facts": facts(inst), "effective": eff,
                })
            taken += 1
            if taken >= per_family:
                break
        if taken < per_family:
            raise RuntimeError(f"only {taken} probe worlds for {family}")
    return rows


def split_of(group, test_fraction=30):
    """Held-out groups: 30% of groups, by hash. Wording ``chatty`` is test-only for fitting."""
    return "test" if corpus.bucket(group) < test_fraction else "train"
