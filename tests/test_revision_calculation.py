from concurrent.futures import ThreadPoolExecutor

import pytest

from loopqwen import revision_calculation as calc


def prompt(a, b):
    return f"Exhibit\nRow | March | April\nOil | {a} | {b}\n\nSum?"


def test_signed_substitution_and_ambiguous_values(tmp_path):
    a, b = prompt("(12.30)", "21"), prompt("15", "21")
    own = ["(-12.30) + 21", "r1 - (-12.30)"]
    result = calc.rebind(a, b, own)
    assert result["answer"] == "21"
    assert result["replacements"] == 2
    assert calc.rebind(a, b, ["12.30 + 21"]) is None
    assert (
        calc.rebind(prompt("12", "12.00"), prompt("15", "12.00"), ["12 + 12"]) is None
    )
    assert calc.rebind(a, b.replace("March", "May"), own) is None
    assert calc.rebind(a, b.replace("Sum?", "Difference?"), own) is None
    assert calc.rebind(a, b.replace("| 21", "| 99"), own) is None
    assert calc.rebind(prompt("100", "21"), prompt("101", "21"), ["100 * 21"]) is None

    key = calc.key("edition", "question", "release", "index", 192)
    with ThreadPoolExecutor(max_workers=6) as pool:
        sizes = list(pool.map(lambda _: calc.store(tmp_path, key, own), range(20)))
    assert calc.restore(tmp_path, key) == (own, sizes[0])
    assert calc.restore(tmp_path, {**key, "model": "other"}) is None
    path = calc.filename(tmp_path, key)
    path.write_bytes(path.read_bytes().replace(b"12.30", b"12.40"))
    with pytest.raises(ValueError, match="verification"):
        calc.restore(tmp_path, key)
