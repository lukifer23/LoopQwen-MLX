"""Lineage m1: hidden-history ledger pairs.

The question: can a compact learned recurrent state preserve information that the
*visible* state does not show but a later operation needs? The fixture (reproduced from
both independent references): one bolt at $2, other lines empty; prefix A adds a persistent
10% total discount, prefix B a 20% one. Both leave stocks [1,0,0], prices [2,3,2] and a $1
total. The identical suffix receives two bolts: totals $5 and $4.

A *pair* is two cases sharing every suffix operation and the queried field, whose prefixes
differ by one balanced edit. Panels:
  hp3 / hp6   identical visible state after the prefix, different queried answer (primary)
  vis         visibly different prefix state, different answer (control)
  noeffect    identical visible state, prefix differs, queried answer identical (control)
  unseen      hidden-policy pairs using percentages (15) absent from every fitting case
  relabel     hp3 pairs with the item lines permuted (entity relabeling)
The references create labels and verify every legal case; they never run a model transition.
"""

from __future__ import annotations

import copy
import random

from loopqwen.v3 import corpus, worlds

TRAIN_BUCKET, DEV_BUCKET = 70, 82           # group bucket: train < 70 <= dev < 82 <= test
QUERIES = ("total", "stock0")
PERSISTENCE = (
    "A total discount or total fee stays in force for the rest of the ledger: after every "
    "later change the total is recomputed from the lines and then every earlier total "
    "discount and fee is applied again, in the order they were given, each rounded down to "
    "a whole dollar."
)


def is_total(move):
    return move["kind"] in ("total_discount", "total_fee")


def visible(state):
    return (tuple(state["stock"]), tuple(state["price"]), int(state["total"]))


def answer_of(case, query):
    e = case["endpoint"]
    return int(e["total"]) if query == "total" else int(e["stock"][0])


def _case(instance):
    r = worlds.cross(instance)
    if not r["ok"]:
        return None
    return {"family": "ledger", "instance": instance, "states": r["states"], "endpoint": r["endpoint"],
            "template": instance["template"], "transitions": len(instance["moves"]),
            "lineage": worlds.lineage_of(instance)}


def suffix_signature(case, j, query):
    """Everything the model sees after the boundary: suffix ops, roster size, query."""
    return worlds.stable({"ops": case["instance"]["moves"][j:], "query": query,
                          "names": [i["name"] for i in case["instance"]["items"]]})


def group_of(case):
    return corpus.structural_group(case)


def _edits(case, j, rng, kind):
    """Candidate twins of ``case`` differing only in the prefix (first ``j`` ops / lines)."""
    inst = case["instance"]
    out = []
    tot = [i for i in range(j) if is_total(inst["moves"][i])]
    if kind == "pct":
        for i in tot:
            m = inst["moves"][i]
            pool = worlds.DISCOUNT_PCTS if m["kind"] == "total_discount" else worlds.FEE_PCTS
            out += [(i, m["kind"], v) for v in pool if v != m["value"]]
    elif kind == "kind":
        for i in tot:
            m = inst["moves"][i]
            other = "total_fee" if m["kind"] == "total_discount" else "total_discount"
            pool = worlds.FEE_PCTS if other == "total_fee" else worlds.DISCOUNT_PCTS
            out += [(i, other, v) for v in pool]
    rng.shuffle(out)
    twins = []
    for i, k, v in out:
        e = copy.deepcopy(inst)
        e["moves"][i] = {"kind": k, "value": v}
        twins.append(e)
    if kind == "order" and len(tot) >= 2:
        a, b = tot[0], tot[1]
        e = copy.deepcopy(inst)
        e["moves"][a], e["moves"][b] = e["moves"][b], e["moves"][a]
        twins.append(e)
    return twins


def _visible_edit(case, j, rng):
    inst = case["instance"]
    twins = []
    for slot in rng.sample(range(3), 3):
        for field, lo, hi in (("price", 2, 7), ("stock", 0, 5)):
            e = copy.deepcopy(inst)
            e[("items")][slot][field] = rng.randint(lo, hi)
            if e["items"][slot][field] != inst["items"][slot][field]:
                twins.append(e)
    return twins


def permute_items(case, perm):
    inst = copy.deepcopy(case["instance"])
    inv = {old: new for new, old in enumerate(perm)}
    inst["items"] = [case["instance"]["items"][old] for old in perm]
    for m in inst["moves"]:
        for key in ("item", "to"):
            if key in m:
                m[key] = inv[m[key]]
    return _case(inst)


def stream_cases(seed, depth, templates=("discount", "flat", "transfer"), limit=3_000_000):
    """Lazy deterministic case stream (no list, no global dedupe)."""
    rng = random.Random(seed)
    for _ in range(limit):
        case = worlds.make("ledger", rng, depth, rng.choice(templates))
        if case is not None:
            yield case


def build_pairs(panel, n, seed, depth, split, edit_cycle=("pct", "kind", "order"), allow_unseen=False,
                bucket=(DEV_BUCKET, 100), exclude_groups=frozenset()):
    """Deterministic pairs for one panel. Returns (pairs, stats)."""
    rng = random.Random(f"{seed}:{panel}")
    saved = (worlds.DISCOUNT_PCTS, worlds.FEE_PCTS)
    if allow_unseen:
        worlds.DISCOUNT_PCTS, worlds.FEE_PCTS = (10, 15, 20, 25), (5, 10, 15)
    try:
        pool = stream_cases(f"{seed}:{panel}", depth)
        pairs, used, counts = [], set(), {k: 0 for k in edit_cycle}
        turn = 0
        for case in pool:
            if len(pairs) >= n:
                break
            g = group_of(case)
            if not (bucket[0] <= corpus.bucket(g) < bucket[1]) or g in exclude_groups:
                continue
            if allow_unseen and not any(m.get("value") == 15 for m in case["instance"]["moves"]):
                continue
            j = split if isinstance(split, int) else rng.choice(split)
            if not any(is_total(m) for m in case["instance"]["moves"][:j]) or not case["instance"]["moves"][j:]:
                continue
            kind = edit_cycle[turn % len(edit_cycle)]
            if panel == "vis":
                twins = _visible_edit(case, j, rng)
            else:
                twins = _edits(case, j, rng, kind)
            query = "stock0" if panel == "noeffect" else "total"
            made = False
            for e in twins:
                twin = _case(e)
                if twin is None:
                    continue
                same_vis = visible(twin["states"][j - 1]) == visible(case["states"][j - 1])
                a, b = answer_of(case, query), answer_of(twin, query)
                if panel == "vis":
                    ok = (not same_vis) and a != b
                elif panel == "noeffect":
                    ok = same_vis and a == b and twin["instance"]["moves"][:j] != case["instance"]["moves"][:j]
                else:
                    ok = same_vis and a != b
                if not ok or suffix_signature(case, j, query) != suffix_signature(twin, j, query):
                    continue
                key = tuple(sorted((case["lineage"], twin["lineage"])))
                if key in used:
                    continue
                used.add(key)
                pid = worlds.stable({"p": panel, "a": case["lineage"], "b": twin["lineage"]})[:14]
                pairs.append({"pair": pid, "panel": panel, "edit": kind if panel != "vis" else "visible", "j": j,
                              "query": query, "a": case, "b": twin,
                              "group": worlds.stable(sorted((group_of(case), group_of(twin))))[:16]})
                counts[kind] += 1
                made = True
                break
            if made:
                turn += 1
        return pairs, counts
    finally:
        worlds.DISCOUNT_PCTS, worlds.FEE_PCTS = saved


# ----------------------------------------------------------------- renditions
def _op_text(i, m, names):
    from loopqwen.v3 import render
    return render._op_line(i, m, names)


def render_pair_member(case, j, query, wording="ledger"):
    """(prefix text, suffix text) with the persistence rule stated in both."""
    inst = case["instance"]
    names = worlds.item_names(inst)
    starts = "\n".join(f"  {i['name']}: {i['stock']} on hand at ${i['price']} each" for i in inst["items"])
    pre_ops = "\n".join(_op_text(n, m, names) for n, m in enumerate(inst["moves"][:j], start=1))
    suf_ops = "\n".join(_op_text(n, m, names) for n, m in enumerate(inst["moves"][j:], start=j + 1))
    ask = ("Report the total." if query == "total" else f"Report the quantity of {names[0]} on hand.")
    if wording == "ledger":
        prefix = f"A stock ledger for three parts. The starting lines are:\n{starts}\n\nApply these operations in order:\n{pre_ops}\n\n{PERSISTENCE}\n"
        suffix = f"Next shift on the same ledger, parts {', '.join(names)}.\n\nApply these further operations in order:\n{suf_ops}\n\n{PERSISTENCE}\n{ask}\n\nAnswer:\n"
    else:
        prefix = f"Inventory sheet. Right now: {starts}\n\nEvents so far:\n{pre_ops}\n\nRule: {PERSISTENCE}\n"
        suffix = f"Continuing the sheet for {', '.join(names)}. More events:\n{suf_ops}\n\nRule: {PERSISTENCE}\n{ask}\n\nAnswer:\n"
    return prefix, suffix


def freeze(pairs_by_panel):
    """Rows with stable ids, texts and the suffix-identity audit. Raises on any mismatch."""
    rows, failures = [], []
    for panel, pairs in pairs_by_panel.items():
        for p in pairs:
            j, q = p["j"], p["query"]
            sig_a, sig_b = suffix_signature(p["a"], j, q), suffix_signature(p["b"], j, q)
            texts = {}
            for wording in ("ledger", "sheet"):
                pa, sa = render_pair_member(p["a"], j, q, wording)
                pb, sb = render_pair_member(p["b"], j, q, wording)
                if sa != sb:
                    failures.append(f"suffix text differs {p['pair']}")
                if pa == pb:
                    failures.append(f"prefix text identical {p['pair']}")
                texts[wording] = {"prefix_a": pa, "prefix_b": pb, "suffix": sa}
            if sig_a != sig_b:
                failures.append(f"suffix signature differs {p['pair']}")
            va, vb = visible(p["a"]["states"][j - 1]), visible(p["b"]["states"][j - 1])
            rows.append({
                "pair": p["pair"], "panel": panel, "edit": p["edit"], "j": j, "query": q, "group": p["group"],
                "lineage_a": p["a"]["lineage"], "lineage_b": p["b"]["lineage"],
                "instance_a": p["a"]["instance"], "instance_b": p["b"]["instance"],
                "visible_a": [list(va[0]), list(va[1]), va[2]], "visible_b": [list(vb[0]), list(vb[1]), vb[2]],
                "visible_equal": va == vb, "answer_a": answer_of(p["a"], q), "answer_b": answer_of(p["b"], q),
                "suffix_signature": sig_a, "texts": texts,
                "states_a": p["a"]["states"], "states_b": p["b"]["states"],
            })
    return rows, failures
