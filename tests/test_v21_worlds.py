"""World generation, independent reference, rendering and wasm agreement."""

from pathlib import Path

import pytest

from loopqwen.worlds import reference
from loopqwen.worlds.generate import FAMILIES, generate, lineage_of
from loopqwen.worlds.render import render
from loopqwen.worlds.verify import Verifier, module_hash

WASM = Path("verifier/loopqwen_world_verifier.wasm")


@pytest.fixture(scope="module")
def verifier():
    return Verifier(WASM)


@pytest.mark.parametrize("family", FAMILIES)
def test_reference_matches_guest(family, verifier):
    for transitions in (1, 2, 3, 6):
        for case in generate(family, 8, seed=41 + transitions, transitions=transitions):
            python = reference.execute(case["instance"])
            guest = verifier.step(case["instance"])
            assert python["ok"] and guest["ok"]
            assert python["states"] == guest["states"]
            assert python["endpoint"] == guest["endpoint"]
            assert verifier.check(case["instance"], case["endpoint"])["matched"]


@pytest.mark.parametrize("family", FAMILIES)
def test_typed_errors(family, verifier):
    case = generate(family, 1, seed=7, transitions=3)[0]
    instance = case["instance"]
    broken = {**instance}
    if family == "routing":
        broken["start"] = 99
        expected = "E_RANGE"
    elif family == "ledger":
        broken["items"] = instance["items"][:2]
        expected = "E_SCHEMA"
    else:
        broken["entities"] = instance["entities"][:3]
        expected = "E_SCHEMA"
    python = reference.execute(broken)
    guest = verifier.step(broken)
    assert python["ok"] is False and guest["ok"] is False
    assert python["error"] == guest["error"] == expected


def test_budget_and_json_errors(verifier):
    assert verifier.call_bytes(b"{")["error"] == "E_JSON"
    assert verifier.call_bytes(b"x" * 70_000)["error"] == "E_BUDGET"
    assert not verifier.identity()["imports"]


def test_rendering_has_gold_format():
    for family in FAMILIES:
        case = generate(family, 1, seed=3, transitions=3)[0]
        for style in ("table", "work_order", "report", "natural"):
            row = render(case, style, probe=True)
            assert "FINAL:" in row["prompt"]
            assert row["expected"]
        free = render(case, "natural", probe=False)
        assert "FINAL:" not in free["prompt"]
        assert free["expected"] == render(case, "table")["expected"]


def test_missing_information_is_unanswerable():
    case = next(
        item for item in generate("ledger", 20, seed=9, transitions=3)
    )
    row = render(case, "table", probe=True, missing=True)
    assert row["expected"] == "UNANSWERABLE"
    assert "unavailable" in row["prompt"]


def test_lineage_is_world_identity():
    case = generate("routing", 1, seed=11, transitions=3)[0]
    clone = {**case["instance"], "moves": [0, 1, 2]}
    assert lineage_of(case["instance"]) == lineage_of(clone)
    assert module_hash() == Verifier(WASM).identity()["module_sha256"]
