import json

import pytest

from loopqwen.generalist_calculator import deliver


def action(steps):
    return json.dumps({"name": "calculate", "arguments": {"steps": steps}})


def test_changed_share_and_stable_cleanup():
    for speakers, expected in ((4, "15"), (3, "20")):
        r = deliver(action(["90-12-18", f"r1/{speakers}"]), finished=True)
        assert r["status"] == "executed" and r["answer"] == expected
        assert r["values"] == ["60", expected]
        assert deliver("18", finished=True) == {"status": "ordinary", "answer": "18"}


@pytest.mark.parametrize(
    "call",
    [
        action(["r1+2"]),
        action(["0/0"]),
        action(["2=3"]),
        '{ "name": "calculate", "arguments":',
        '{"name":"calculate","arguments":{"steps":["2+2"],"steps":["4+4"]}}',
    ],
)
def test_invalid_calculation_is_never_delivered_as_a_number(call):
    assert deliver(call, finished=True)["status"] == "invalid"
    assert deliver(call, finished=True)["answer"] == ""


def test_only_completed_calculator_calls_execute():
    assert deliver(action(["0.1+0.2"]), finished=True)["answer"] == "0.3"
    assert deliver(action(["5/2"]), finished=False) == {
        "status": "unfinished",
        "answer": "",
    }
    raw = '{"cap":14300,"decision":"decline"}'
    assert deliver(raw, finished=True) == {"status": "ordinary", "answer": raw}


def test_checked_equation_uses_the_last_explicit_supported_expression():
    from loopqwen.checked_equation import check

    text = "Work: ((186-26)/26) × 100 = 673.08%.\n</think>\n673.08%"
    value, trace = check(text, True)
    assert value == "615.3846153846154%"
    assert trace["computed"] == "8000/13"
    for work, answer in [
        ("2 / 3 = 0.67", "0.67"),
        ("527.7 - 257.6 = 170.1", "99"),
        ("2 + 2 = 5 / 2", "5"),
        ("2 ^ 3 + 3 = 11", "11"),
        ("10 / 0 = 0", "0"),
        ("2 + 3 = 4e2", "4"),
    ]:
        assert check(work + "\n</think>\n" + answer, True) == (answer, None)
    assert check(text, False) == ("673.08%", None)
