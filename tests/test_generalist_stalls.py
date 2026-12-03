from scripts.generalist_stalls import CLOSE, trigger


def test_repetition_trigger_uses_only_prefix_before_delivery():
    repeat = list(range(8)) * 8
    assert trigger(repeat, 72) == 64
    assert trigger(repeat + [999], 72) == 64
    assert trigger([CLOSE] + repeat, 100) is None
    assert trigger(repeat[:63] + [CLOSE] + repeat, 200) is None
    assert trigger(repeat, 70) is None
    assert trigger(list(range(128)), 128) is None


def test_old_repetitions_expire_from_the_live_window():
    same = list(range(8))
    separated = same + list(range(100, 170)) + same + list(range(200, 270)) + same
    assert trigger(separated, 256) is None
