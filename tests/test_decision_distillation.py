from scripts.generalist_decision_programs import expression
from scripts.generalist_decision_results import effect


def test_program_audit_expands_references_and_preserves_noncommutative_order():
    source = ["(12) - (4)", "r1 / (4)", "r2 * 100"]
    assert expression(source) == expression(["100 * ((12 - 4) / 4)"])
    assert expression(source) != expression(["100 * (4 / (12 - 4))"])


def test_stratified_primary_pairs_training_orders_within_source():
    def portfolio(finqa, tatqa):
        return {
            "exhibits": dict.fromkeys(range(64), finqa),
            "calculator-tatqa": dict.fromkeys(range(52), tatqa),
        }

    a, b = portfolio(True, False), portfolio(False, True)
    assert effect([(a, b)])["interval"] == [(64 - 52) / 116] * 2
    assert effect([(a, b), (b, a)])["interval"] == [0.0, 0.0]


def test_training_reference_links_only_unambiguous_publisher_results():
    import pytest

    from scripts.generalist_school_programs import linked

    question = "Ari packed 8 bags with 3 pears each and then gave away 5 pears."
    solution = "<<8*3=24>> pears, then <<24-5=19>> pears.\n#### 19"
    ref = linked(question, solution)
    assert ref["steps"] == ["8*3", "r1-5"]
    assert [
        question[a:b]
        for step in ref["public_operands"]
        for entry in step
        for a, b in entry["spans"]
    ] == ["8", "3", "5"]
    with pytest.raises(ValueError, match="ambiguous"):
        linked(question + " There were also 24 apples.", solution)
