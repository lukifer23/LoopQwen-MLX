import math

import mlx.core as mx
import pytest

from scripts.generalist_calendar_system import answer
from scripts.generalist_operand_fit import alignment
from scripts.generalist_operand_results import paired_sources


def test_equal_value_mentions_share_probability_mass():
    # Both of the first two public mentions support the same literal.
    with mx.stream(mx.cpu):
        hidden = mx.array([[1, 0], [1, 0], [0, 1], [1, 0]])
        loss, hit = alignment(
            hidden, mx.array([0, 1, 2]), mx.array([3]), mx.array([[True, True, False]])
        )
        assert float(loss) == pytest.approx(math.log1p(math.exp(-10) / 2), abs=1e-6)
        assert float(hit) == 1


def test_matched_orders_remain_one_observation_per_source():
    control = {
        str(i): {"group": str(i), "family": "x", "content": False} for i in range(32)
    }
    altered = {k: {**r, "content": True} for k, r in control.items()}
    result = paired_sources([(altered, control), (control, altered)], "content")
    assert result["sources"] == 32
    assert result["gain"] == 0
    assert result["interval"] == [0, 0]


def test_calendar_unknown_question_and_inclusive_cutoff():
    state = {"kind": "calendar-cutoffs-v1", "cutoffs": {"Rowan": 990}}
    template = (
        "Can Rowan accept a {} UTC submission under this edition? Reply YES or NO."
    )
    assert answer(state, template.format("16:30")) == "YES"
    assert answer(state, template.format("16:31")) == "NO"
    assert answer(state, template.format("16:60")) == "UNKNOWN"
    assert answer(state, "Why is Rowan exempt from clearance?") == "UNKNOWN"
