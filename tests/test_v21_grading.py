"""Corrected natural-answer grading for the v2.1 worlds."""

import gzip
import json
from pathlib import Path

import pytest

from loopqwen.v21_grading import check_pairs, grade, strict_verdict

GRADES = Path("docs/measurements/loopqwen-v21/mechanism/grades.json.gz")
NATURAL = Path("research/sources/loopqwen-v21/worlds/natural.json.gz")

POWER = {
    "family": "power",
    "entities": [
        {"name": "north", "capacity": 4, "demand": 3},
        {"name": "south", "capacity": 5, "demand": 2},
        {"name": "east", "capacity": 3, "demand": 1},
        {"name": "west", "capacity": 2, "demand": 0},
    ],
    "moves": [{"kind": "verify", "from": 0, "to": 0, "amount": 0}],
}
LEDGER = {
    "family": "ledger",
    "items": [
        {"name": "bolt", "stock": 3, "price": 2},
        {"name": "nut", "stock": 2, "price": 3},
        {"name": "cap", "stock": 1, "price": 4},
    ],
    "moves": [{"kind": "ship", "item": 0, "value": 1}],
    "query": 0,
}
ROUTING = {"family": "routing", "nodes": ["A", "B", "C"], "edges": [], "start": 0,
           "moves": [0]}


def test_accepted_sentence_credits_infeasible_case():
    result = grade("power", "INFEASIBLE", "The ring did not balance.", POWER)
    assert result["correct"] and result["complete"]
    assert strict_verdict("The ring did not balance.")


def test_accepted_sentence_is_wrong_on_feasible_case():
    expected = "FEASIBLE north=3, south=2, east=1, west=0"
    result = grade("power", expected, "The ring did not balance.", POWER)
    assert not result["correct"]
    assert result["fields"]["negative"] is True


def test_verdict_with_partial_allocation_is_not_credited():
    expected = "FEASIBLE north=3, south=2, east=1, west=0"
    text = "The ring did not balance. north=3, south=2"
    result = grade("power", expected, text, POWER)
    assert not result["correct"]
    assert result["class"] in ("verdict_with_detail", "contradictory")


def test_contradictory_answer_is_never_correct():
    instance = {
        "family": "power",
        "entities": [dict(entity) for entity in POWER["entities"]],
        "moves": POWER["moves"],
    }
    instance["entities"] = [
        {"name": "north", "capacity": 4, "demand": 1},
        {"name": "south", "capacity": 5, "demand": 0},
        {"name": "east", "capacity": 3, "demand": 0},
        {"name": "west", "capacity": 2, "demand": 0},
    ]
    text = "The ring did not balance. north=1, south=0, east=0, west=0"
    result = grade("power", "FEASIBLE north=1, south=0, east=0, west=0", text, instance)
    assert result["class"] == "contradictory"
    assert not result["correct"]


def test_incomplete_ledger_answer_is_not_complete_or_correct():
    result = grade("ledger", "stock=2; total=13", "FINAL: total=13", LEDGER)
    assert not result["correct"]
    assert result["class"] == "incomplete"
    assert result["fields"]["total"] == 13
    assert result["fields"]["stock"] is None


def test_complete_ledger_answer_is_correct():
    result = grade("ledger", "stock=2; total=13", "stock=2, total=13", LEDGER)
    assert result["correct"] and result["complete"]


def test_wrong_total_breaks_a_complete_answer():
    result = grade("ledger", "stock=2; total=13", "stock=2, total=12", LEDGER)
    assert result["class"] == "complete"
    assert not result["correct"]


def test_routing_parses_the_node_label():
    result = grade("routing", "B", "FINAL: B", ROUTING)
    assert result["correct"] and result["complete"]
    assert not grade("routing", "B", "FINAL: C", ROUTING)["correct"]


def test_paired_ids_reject_a_mismatch():
    left = [{"case_id": "a"}, {"case_id": "b"}]
    assert check_pairs(left, list(left))["ok"]
    reordered = [{"case_id": "b"}, {"case_id": "a"}]
    assert not check_pairs(left, reordered)["ok"]
    with pytest.raises(ValueError):
        check_pairs(left, [{"case_id": "a"}])


@pytest.mark.skipif(not GRADES.is_file() or not NATURAL.is_file(), reason="archived grades")
def test_archived_anchors_reproduce():
    """The narrow rule reproduces the published correction; the broad rule adds two."""
    grades = json.load(gzip.open(GRADES, "rt"))
    index = {
        row["case_id"]: row for row in json.load(gzip.open(NATURAL, "rt"))
    }
    for depth, expected_strict, expected_broad in (("1", 80, 81), ("3", 93, 94)):
        rows = grades["natural_free"][depth]
        strict = 0
        broad = 0
        for row in rows:
            result = grade(
                row["family"], row["expected"], row["text"],
                index[row["case_id"]]["instance"], row.get("missing", False),
            )
            broad += int(result["correct"])
            strict += int(
                row["correct"]
                or (
                    row["family"] == "power"
                    and row["expected"].strip().upper() == "INFEASIBLE"
                    and strict_verdict(row["text"])
                )
            )
        assert strict == expected_strict
        assert broad == expected_broad
