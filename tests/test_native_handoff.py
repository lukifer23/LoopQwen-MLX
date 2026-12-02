import json

import pytest

from scripts.native_handoff import strict
from scripts.native_handoff_panel import PANEL, identity
from scripts.native_policy import panel


@pytest.mark.parametrize(
    ("text", "answer", "conflict"),
    [
        (" 0123\t", "0123", False),
        ("12345", None, False),
        ("１２３４", None, False),
        ("1234 5678", None, True),
        ("1234 or 1234", None, False),
        ("FINAL: 1234", None, False),
    ],
)
def test_strict_code_grammar(text, answer, conflict):
    result = strict(text)
    assert result == {
        "answer": answer,
        "malformed": answer is None,
        "conflicting": conflict,
    }


def test_frozen_pair_ids_identify_rendered_content():
    seen = set()
    for line in PANEL.read_text().splitlines():
        row = json.loads(line)
        key = row.pop("id")
        assert key == row["split"] + "-" + identity(row) and key not in seen
        assert len(set(row["gold"])) == 2
        assert len(row["prefix_ids"][0]) == len(row["prefix_ids"][1])
        seen.add(key)


def test_each_visible_half_of_policy_world_is_label_balanced():
    for group in panel():
        for field in ("prefix", "suffix"):
            for text in {r[field] for r in group["cases"]}:
                labels = [r["gold"] for r in group["cases"] if r[field] == text]
                assert labels.count("HOLD") == labels.count("RELEASE")
