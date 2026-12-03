import pytest
from scripts.generalist_mine import judgment


@pytest.mark.parametrize(
    ("family", "delivery", "gold", "expected"),
    [
        ("checked-report", "527.7 - 257.6 = 170.1", "270.1", False),
        ("checked-report", "527.7 - 257.6 = 270.1", "270.1", True),
        ("checked-report", "527.7 - 270.1 = 257.6", "270.1", None),
        ("checked-report", "The decline was 12% in 2014.", "12%", None),
        ("checked-report", "0.12", "12%", None),
        ("checked-report", "12 percent", "12%", True),
        ("checked-math", "5,136", "5136", True),
        ("checked-math", "9 / 0 = 8", "8", None),
        ("grounded-inference", "**False.**", "true", False),
        ("grounded-inference", "If true, this would be false.", "false", None),
        ("explained-science", "Answer: (C)", "C", True),
        ("explained-science", "Options B and C are possible.", "C", None),
    ],
)
def test_only_unambiguous_visible_answers_train_preferences(
    family, delivery, gold, expected
):
    assert judgment(family, delivery, gold) is expected
