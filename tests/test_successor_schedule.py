"""Production progression and strict document routing are independent of fit invocation."""

from collections import Counter
import pytest
from scripts.paired_successor_data import LIMITS, episode, stage
from scripts.routing_successor_data import score


class CharTokens:
    ids = staticmethod(lambda s: list(s.encode("utf8")))


@pytest.mark.parametrize("index,end", enumerate(LIMITS))
def test_exact_transition(index, end):
    assert [stage(s) for s in (end - 1, end, end + 1)] == [
        index,
        index,
        index + 1 if index < 5 else 4,
    ]


def test_late_mixture_and_restart_cursor():
    assert Counter(stage(i) for i in range(2001, 5001)) == {4: 1000, 5: 1000, 6: 1000}
    net = CharTokens()
    whole = [[episode(net, s, b)[0] for b in range(4)] for s in range(824, 833)]
    fresh = [
        [episode(CharTokens(), s, b)[0] for b in range(4)] for s in range(828, 833)
    ]
    assert whole[4:] == fresh
    for batch in whole:
        assert [r["mixed"] for r in batch] == ["carry", "full", "carry", "full"]
        for r in batch:
            assert (
                r["stage"] == 3
                and r["loss_start"] == sum(r["length"]) - 1
                and r["loss_length"] == len(r["answer"])
            )


def test_routing_terminal_line():
    labs = ["A", "B", "C"]
    path = ["A", "C"]
    assert score("Trace: A -> C\nFINAL: C.\n", labs, path)["trace_exact"]
    assert score("FINAL: C.", labs, path)["correct"]
    for wrong in ("FINAL: C!", "FINAL: B\nFINAL: C", "FINAL: C\nmore", "FINAL: D", ""):
        assert not score(wrong, labs, path)["correct"]
