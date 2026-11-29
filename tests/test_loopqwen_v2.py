"""Exercise zero-exit fidelity, trained correction routes and executable outcome grading."""

from dataclasses import replace

import mlx.core as mx
from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs

from loopqwen.looped_model import LoopedModel
from loopqwen.recurrence import Span
from loopqwen.v2 import install
from loopqwen.worker import acquire
from scripts.loopqwen_v2_grade import semantic, sql_pass


def test_first_exit_matches_after_real_second_visit_and_cached_decode():
    acquire()
    args = TextModelArgs(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=24,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        linear_num_value_heads=2,
        linear_num_key_heads=1,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        full_attention_interval=4,
        vocab_size=128,
        tie_word_embeddings=True,
    )
    mx.random.seed(371)
    m = LoopedModel(TextModel(args), Span(12, 4, 1, "input_anchor"), 0.8)
    m.eval()
    tokens = mx.array([[21, 4, 71, 8, 11, 15]])
    ordinary = m(tokens)
    mx.eval(ordinary)
    install(m, 2, 371)
    assert mx.array_equal(ordinary, m(tokens)).item()
    m.merge_visits.output.weight = mx.random.normal(m.merge_visits.output.weight.shape)
    k2 = m(tokens)
    assert not mx.array_equal(k2, ordinary).item()
    assert mx.array_equal(
        k2, m.project(m.suffix(list(m.block_states(tokens, 2))[-1]))
    ).item()
    history = m.make_cache()
    blocks = mx.concatenate(
        [m(tokens[:, :3], history), m(tokens[:, 3:], history)], axis=1
    )
    assert mx.allclose(blocks, k2, atol=2e-5, rtol=1e-5).item()
    assert all(history.slots[i, 0] is not history.slots[i, 1] for i in range(12, 16))
    m.span = replace(m.span, passes=1)
    assert mx.array_equal(m(tokens), ordinary).item()


def test_trajectory_requires_grounded_calculation_and_general_sql():
    spec = {"expression": "9*14-23", "operands": [9, 14, 23]}
    assert semantic({"steps": ["14*9", "r1-23"]}, spec)
    assert not semantic({"steps": ["103"]}, spec)
    assert semantic({"steps": ["24+24"]}, {"expression": "24*2", "operands": [24, 2]})
    assert not semantic({"steps": ["48"]}, {"expression": "24*2", "operands": [24, 2]})
    sql = {
        "ddl": "jobs(n INTEGER)",
        "sets": [[[3], [6]], [[-1]], []],
        "query": "SELECT SUM(n) FROM jobs",
    }
    assert sql_pass("SELECT SUM(n) FROM jobs", sql)
    assert not sql_pass("SELECT 9", sql)
