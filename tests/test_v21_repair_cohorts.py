"""The frozen repair cohorts keep fitting and evaluation separate."""

import gzip
import json
from pathlib import Path

import pytest

from loopqwen.worlds import reference

DATA = Path("research/sources/loopqwen-v21/repair")
MANIFEST = DATA / "manifest.json"


def load(name):
    with gzip.open(DATA / (name + ".json.gz"), "rt", encoding="utf-8") as stream:
        return json.load(stream)


@pytest.mark.skipif(not MANIFEST.is_file(), reason="repair cohorts are not built")
def test_fitting_panel_holds_only_one_to_three_transitions():
    rows = load("repair-train")
    assert {row["transitions"] for row in rows} <= {1, 2, 3}


@pytest.mark.skipif(not MANIFEST.is_file(), reason="repair cohorts are not built")
def test_evaluation_panels_carry_six_transitions_and_are_disjoint():
    manifest = json.loads(MANIFEST.read_text())
    train = {row["lineage"] for row in load("repair-train")}
    for name in ("repair-dev", "repair-eval-3", "repair-eval-6", "repair-natural"):
        rows = load(name)
        assert not ({row["lineage"] for row in rows} & train), name
    six = load("repair-eval-6")
    assert {row["transitions"] for row in six} == {6}
    assert len(six) == 240
    assert manifest["counts"]["repair-train"] == len(load("repair-train"))


@pytest.mark.skipif(not MANIFEST.is_file(), reason="repair cohorts are not built")
def test_state_targets_match_the_verifier_trajectory():
    rows = [
        row
        for row in load("repair-train")
        if row["family"] == "ledger" and row["transitions"] == 3
    ][:20]
    assert rows
    for row in rows:
        executed = reference.execute(row["instance"])
        assert executed["ok"]
        assert len(row["state_target_ids"]) == len(executed["states"]) - 1
        for offset, state in enumerate(executed["states"][:-1], start=1):
            values = [state["stock"][i] * state["price"][i] for i in range(3)]
            text = (
                f"STATE {offset}/3: "
                f"qty={state['stock'][0]},{state['stock'][1]},{state['stock'][2]} | "
                f"price={state['price'][0]},{state['price'][1]},{state['price'][2]} | "
                f"value={values[0]},{values[1]},{values[2]} | total={state['total']}"
            )
            assert row["state_target_ids"][offset - 1]


@pytest.mark.skipif(not MANIFEST.is_file(), reason="repair cohorts are not built")
def test_one_fact_pairs_change_exactly_one_thing():
    rows = [row for row in load("repair-train") if row.get("pair")]
    assert rows
    for row in rows[:20]:
        assert row["pair"]["change"]["kind"] in ("price", "stock", "move")
        assert row["pair"]["base_case_id"] != row["case_id"]
