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
