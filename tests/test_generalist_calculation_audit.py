import pytest

from scripts.generalist_calculation_audit import proposed


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("527.7 - 257.6 = 170.1", "2701/10"),
        ("4250 / 9241 = 45.6%", "46"),
        ("100 * 15 / 60 = 20%", "25"),
        ("(15 / 60) * 100 = 20%", "25"),
        ("1,000 + 25 = 100", "1025"),
    ],
)
def test_replay_uses_model_operands_and_preserves_display_units(expression, expected):
    result = proposed("</think>" + expression, expression)
    assert result["displayed_value"] == expected
    assert not result["rounding_compatible"]


def test_visible_answer_must_commit_to_the_final_expression():
    assert proposed("10 + 5 = 40\n</think>\n15", "15") is None
    assert proposed("10 + 5 = 40%\n</think>\n40 million", "40 million") is None
    assert proposed("10 + 5 = 40", "") is None
    assert proposed("</think>1,2 + 5 = 40", "1,2 + 5 = 40") is None
    assert proposed("2 / 3 = 0.67\n</think>0.67", "0.67")["rounding_compatible"]
