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


def test_rotation_requires_two_valid_restart_generations(tmp_path):
    import pytest

    from loopqwen.io import digest, save
    from scripts.loopqwen_v2_rotation import rotate

    for n in range(1, 4):
        path = tmp_path / f"step-{n:04d}"
        path.mkdir()
        for f in ("adapters", "optimizer"):
            mx.save_safetensors(str(path / (f + ".safetensors")), {"x": mx.array([n])})
        save(path / "registration.json", {"branch": "test"})
        sha = {p.name: digest(p) for p in path.iterdir()}
        save(path / "state.json", dict(step=n, identity={"seed": 1}, hashes=sha))
    last = tmp_path / "step-0003"
    save(
        tmp_path / "latest.json",
        dict(path=last.name, previous="step-0002", state=digest(last / "state.json")),
    )
    older = tmp_path / "step-0001"
    prev = tmp_path / "step-0002/optimizer.safetensors"
    data = prev.read_bytes()
    prev.write_bytes(data[:-1])
    with pytest.raises(ValueError):
        rotate(tmp_path, apply=True)
    assert older.exists()
    prev.write_bytes(data)
    assert rotate(tmp_path)["generations"][0]["name"] == older.name
    rotate(tmp_path, apply=True)
    assert not older.exists() and prev.exists() and last.exists()


def test_cold_cache_checks_every_archived_and_restored_byte(tmp_path):
    import subprocess
    import tarfile
    import pytest
    import shutil

    from loopqwen.io import digest
    from scripts.loopqwen_feature_storage import check_archive

    if not shutil.which("zstd"):
        pytest.skip("zstd is required for the optional historical cache archive")
    tensor = tmp_path / "00000.safetensors"
    mx.save_safetensors(str(tensor), {"feature": mx.array([3, 1, 4])})
    index = {tensor.name: dict(bytes=tensor.stat().st_size, sha256=digest(tensor))}
    raw = tmp_path / "cache.tar"
    with tarfile.open(raw, "w") as tar:
        tar.add(tensor, arcname=tensor.name)
    archive = tmp_path / "cache.tar.zst"
    subprocess.run(["zstd", "-q", str(raw), "-o", str(archive)], check=True)
    restored = tmp_path / "restored"
    restored.mkdir()
    check_archive(archive, index, restored)
    assert (restored / tensor.name).read_bytes() == tensor.read_bytes()
    index[tensor.name]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Archived payload differs"):
        check_archive(archive, index)
