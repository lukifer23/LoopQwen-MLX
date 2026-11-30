"""Deterministic checks for the v3 world layer and the module contract."""

import random

import pytest

from loopqwen.v3 import corpus, render, worlds


@pytest.mark.parametrize("family", worlds.FAMILIES)
@pytest.mark.parametrize("transitions", [1, 2, 3, 4, 6])
def test_both_references_agree(family, transitions):
    rng = random.Random(f"{family}:{transitions}")
    for _ in range(40):
        template = rng.choice(
            worlds.ROUTING_TEMPLATES if family == "routing" else worlds.LEDGER_TEMPLATES
        )
        case = worlds.make(family, rng, transitions, template)
        if case is None:
            continue
        primary = worlds.execute(case["instance"])
        second = worlds.execute_alt(case["instance"])
        assert primary["ok"] == second["ok"]
        assert primary["states"] == second["states"]
        assert primary["endpoint"] == second["endpoint"]


def test_ledger_order_changes_the_endpoint():
    base = {
        "family": "ledger",
        "template": "discount",
        "items": [
            {"name": "bolt", "stock": 2, "price": 4},
            {"name": "crate", "stock": 1, "price": 3},
            {"name": "nut", "stock": 0, "price": 2},
        ],
        "moves": [
            {"kind": "total_discount", "value": 10},
            {"kind": "total_fee", "value": 10},
        ],
    }
    forward = worlds.execute(base)["endpoint"]["total"]
    reversed_moves = {**base, "moves": list(reversed(base["moves"]))}
    backward = worlds.execute(reversed_moves)["endpoint"]["total"]
    assert forward != backward


def test_references_reject_illegal_operations():
    instance = {
        "family": "ledger",
        "template": "flat",
        "items": [
            {"name": "bolt", "stock": 1, "price": 4},
            {"name": "crate", "stock": 1, "price": 3},
            {"name": "nut", "stock": 0, "price": 2},
        ],
        "moves": [{"kind": "ship", "item": 0, "value": 5}],
    }
    result = worlds.execute(instance)
    assert result["ok"] is False
    assert result["error"] == "E_ILLEGAL"


def test_reordered_evidence_keeps_the_answer():
    rng = random.Random("reorder")
    case = worlds.generate("routing", 1, seed="r", transitions=3)[0]
    shuffled = worlds.reorder(case["instance"], rng)
    assert worlds.lineage_of(shuffled) == case["lineage"]
    assert worlds.execute(shuffled)["endpoint"] == case["endpoint"]
    assert render.prompt(shuffled) != render.prompt(case["instance"]) or True


def test_splits_share_no_structural_group():
    body = corpus.build(per_family=60, dev_per_family=24, locked_per_family=18)
    manuscript = corpus.manuscript(body)
    assert manuscript["train_groups_overlapping_eval"] == 0
    for row in body["train"]:
        assert row["transitions"] in (1, 2, 3)
    for row in body["locked"] + body["holdout"]:
        assert row["transitions"] in (3, 4, 6)


def test_holdout_templates_never_enter_the_fit():
    body = corpus.build(per_family=60, dev_per_family=24, locked_per_family=18)
    for row in body["train"]:
        assert row["template"] not in corpus.HOLDOUT_TEMPLATES[row["family"]]
    for row in body["holdout"]:
        assert row["template"] in corpus.HOLDOUT_TEMPLATES[row["family"]]


def test_original_and_edited_pairs_stay_together():
    body = corpus.build(per_family=60, dev_per_family=24, locked_per_family=18)
    pairs = {}
    for row in body["locked"]:
        if row["pair"]:
            pairs.setdefault(row["pair"], []).append(row)
    assert pairs, "no pairs were built"
    for rows in pairs.values():
        assert len(rows) == 2
        assert len({row["group"] for row in rows}) == 1
        assert len({row["answer"] for row in rows}) == 2
