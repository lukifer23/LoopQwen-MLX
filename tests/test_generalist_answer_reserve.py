import mlx.core as mx

from scripts.generalist_answer_reserve import CLOSE, AnswerBoundary
from scripts.generalist_finance import returned_literal_in_work


def test_answer_boundary_counts_only_new_tokens_and_forces_once():
    # A user's prompt may quote a previous closing tag. The new turn remains open.
    boundary = AnswerBoundary(prompt_tokens=2, cap=66)
    with mx.stream(mx.cpu):
        logits = mx.zeros((1, CLOSE + 1))
        prompt = [CLOSE, 10]
        assert boundary(mx.array(prompt + [11]), logits) is logits
        changed = boundary(mx.array(prompt + [11, 12]), logits)
        assert mx.argmax(changed).item() == CLOSE
        assert mx.isfinite(changed).sum().item() == 1
        assert boundary.natural_token == 0
        assert boundary(mx.array(prompt + [11, 12, CLOSE]), logits) is logits
        closed = AnswerBoundary(prompt_tokens=2, cap=66)
        assert closed(mx.array(prompt + [CLOSE, 12]), logits) is logits
        assert closed.natural_token is None


def test_generated_work_cannot_receive_credit_for_a_larger_or_visible_number():
    assert returned_literal_in_work("The result is 270.1.", "270.1")
    assert not returned_literal_in_work("The result is −270.1.", "270.1")
    assert not returned_literal_in_work("1,270.1 and 270.11", "270.1")
    assert not returned_literal_in_work("I will answer. </think>270.1", "270.1")
