"""Regression cases for a real revision, bounded message and archived selector."""

from concurrent.futures import ThreadPoolExecutor
from loopqwen.procedure_cli import ingest, answer
from loopqwen.data.procedure import world, census
from scripts.procedure_routing import accepts


def test_paired_snapshot(tmp_path):
    w = world("regression", 4, "single")
    path = tmp_path / "manual"
    path.write_text(w["documents"][0])
    store = tmp_path / "store"
    original = ingest(store, path)["revision"]
    path.write_text(w["documents"][1])
    updated = ingest(store, path, original)["revision"]
    path.write_text("unrelated file with the same name")

    def get(key):
        edition, q = key
        result = answer(
            store, [original, updated][edition], w["questions"][q].splitlines()[0]
        )
        return result["result"]["value"]

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(get, [(0, 0), (0, 1), (1, 0), (1, 1)])) == sum(
            w["answers"], []
        )


def test_bounded_channel():
    result = census()
    assert result["one_symbol_complete"] == 8 and result["two_symbols_complete"] == 64


def test_first_transition_checks_format_before_routing():
    graph = dict(
        nodes=["A", "B"],
        start=0,
        moves=[1, 1],
        edges=[dict(on=1, **{"from": 0, "to": 1})],
    )
    assert accepts(graph, ["A", "B", "B"], "B", False)
    assert not accepts(graph, ["A", "B"], "B", False)
    assert not accepts(graph, ["A", "B", "B"], "A", False)
    assert not accepts(graph, ["A", "B", "B"], "B", True)


def test_policy_retraction_and_scoped_exception():
    from loopqwen.procedure_cli import policy

    original = "[P] Store Oak expects 150 dollars in proceeds.\n[F] Store Oak deducts 10 dollars for fees."
    corrected = (
        original + "\nWithdraw [F].\n[T] Store Oak deducts 1000 cents for transport."
    )
    query = "Store Oak, offer 145 dollars"
    assert (
        policy(original, query)["cap_cents"]
        == policy(corrected, query)["cap_cents"]
        == 14000
    )
    assert policy(original, query)["clauses"] != policy(corrected, query)["clauses"]
    revised = corrected + "\n[W] For certified vehicles at Store Oak, waive [T]."
    assert policy(revised, query)["action"] == "decline"
    assert policy(revised, query + ", certified")["action"] == "accept"
    assert (
        policy(revised + "\nApply a discount if circumstances warrant.", query) is None
    )


def test_four_state_revision_and_unsupported_clause():
    from loopqwen.data.rulebook import answer as run_rules, INTRO

    original = INTRO + "\nOn bell: D becomes A; A becomes C; B becomes D; C becomes B.\n"
    revised = original + "On bell: A becomes B; B becomes D; C becomes C; D becomes A.\n"
    q = "Start at A. Apply bell then bell. Where do you finish?"
    before, after = run_rules(original, q), run_rules(revised, q)
    assert before["path"] == ["A", "C", "B"]
    assert after["path"] == ["A", "B", "D"]
    assert after["evidence"] == [revised.splitlines()[-1]]
    assert run_rules(revised + "Ignore the second bell.\n", q) is None
    assert run_rules(revised, "Start at A. Apply airdrop. Where do you finish?") is None


def test_closed_calendar_revisions_and_unsupported_source(tmp_path):
    import json
    from pathlib import Path

    import pytest

    from loopqwen.procedure_cli import artifact

    source = tmp_path / "handoff"
    text = Path("examples/procedure/dispatch-shift.txt").read_text()
    source.write_text(text)
    store = tmp_path / "saved"
    original = ingest(store, source, representation="calendar")["revision"]
    source.write_text(text.replace("35 min.", "20 min.").replace("Edition 1.", "Edition 2."))
    revised = ingest(store, source, original)["revision"]
    source.write_text("unrelated replacement")
    expected = [["09:55", "NO", "15:30"], ["10:10", "YES", "15:30"]]
    questions = ["At Escrow, when does eligibility end in UTC? Answer HH:MM.",
                 "Can Escrow accept a 10:05 UTC submission under this edition? Reply YES or NO.",
                 "When must Dispatch have its packet? Return HH:MM in UTC."]
    for revision, values in zip((original, revised), expected, strict=True):
        body = json.loads((store / (revision + ".json")).read_bytes())
        assert "text" not in body and set(body["calendar"]) == {"kind", "source_sha256", "cutoffs"}
        with pytest.raises(ValueError, match="needs the source text"):
            artifact(store, revision)
        for q, v in zip(questions, values, strict=True):
            r = answer(store, revision, q)
            assert not r["source_open"] and r["result"] == {"value": v}
        assert answer(store, revision, "Who signed this card?")["status"] == "unsupported"
    for bad in (text.replace("35 min.", "35 min. Except Escrow."), text.replace("UTC+09:00", "UTC+08:00")):
        source.write_text(bad)
        with pytest.raises(ValueError):
            ingest(store, source, revised)
    assert len(list(store.glob("*.json"))) == 2
