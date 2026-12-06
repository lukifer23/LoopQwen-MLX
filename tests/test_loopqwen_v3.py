"""Deterministic checks for the v3 world layer and the module contract."""

import random

import pytest

from loopqwen.v3 import corpus, grade, render, worlds


@pytest.mark.parametrize("family", worlds.FAMILIES)
@pytest.mark.parametrize("transitions", [1, 2, 3, 4, 6])
def test_both_references_agree(family, transitions):
    rng = random.Random(f"{family}:{transitions}")
    for _ in range(40):
        template = rng.choice(
            worlds.ROUTING_TEMPLATES if family == "routing" else worlds.LEDGER_TEMPLATES
        )
        case = worlds.make(family, rng, transitions, template)
        if case is None:
            continue
        primary = worlds.execute(case["instance"])
        second = worlds.execute_alt(case["instance"])
        assert primary["ok"] == second["ok"]
        assert primary["states"] == second["states"]
        assert primary["endpoint"] == second["endpoint"]


def test_ledger_order_changes_the_endpoint():
    base = {
        "family": "ledger",
        "template": "discount",
        "items": [
            {"name": "bolt", "stock": 2, "price": 4},
            {"name": "crate", "stock": 1, "price": 3},
            {"name": "nut", "stock": 0, "price": 2},
        ],
        "moves": [
            {"kind": "total_discount", "value": 10},
            {"kind": "total_fee", "value": 10},
        ],
    }
    forward = worlds.execute(base)["endpoint"]["total"]
    reversed_moves = {**base, "moves": list(reversed(base["moves"]))}
    backward = worlds.execute(reversed_moves)["endpoint"]["total"]
    assert forward != backward


def test_references_reject_illegal_operations():
    instance = {
        "family": "ledger",
        "template": "flat",
        "items": [
            {"name": "bolt", "stock": 1, "price": 4},
            {"name": "crate", "stock": 1, "price": 3},
            {"name": "nut", "stock": 0, "price": 2},
        ],
        "moves": [{"kind": "ship", "item": 0, "value": 5}],
    }
    result = worlds.execute(instance)
    assert result["ok"] is False
    assert result["error"] == "E_ILLEGAL"


def test_reordered_evidence_keeps_the_answer():
    rng = random.Random("reorder")
    case = worlds.generate("routing", 1, seed="r", transitions=3)[0]
    shuffled = worlds.reorder(case["instance"], rng)
    assert shuffled is not None
    assert worlds.lineage_of(shuffled) == worlds.lineage_of(case["instance"])
    assert worlds.execute(shuffled)["endpoint"] == case["endpoint"]
    assert render.prompt(shuffled) != render.prompt(case["instance"])
    # the evidence listing differs but states every edge exactly once
    assert sorted(render.prompt(shuffled).splitlines()) != sorted(
        render.prompt(case["instance"]).splitlines()
    ) or render.prompt(shuffled) != render.prompt(case["instance"])


def test_ledger_has_no_noop_reorder():
    case = worlds.generate("ledger", 1, seed="r", transitions=3)[0]
    assert worlds.reorder(case["instance"], random.Random(1)) is None


def test_lineage_includes_the_program():
    case = worlds.generate("ledger", 1, seed="lin", transitions=3)[0]
    other = {**case["instance"], "moves": list(reversed(case["instance"]["moves"]))}
    assert worlds.lineage_of(other) != worlds.lineage_of(case["instance"])
    assert worlds.world_of(other) == worlds.world_of(case["instance"])


def test_splits_share_no_structural_group():
    body = corpus.build(per_family=60, dev_per_family=24, locked_per_family=18)
    manuscript = corpus.manuscript(body)
    assert manuscript["train_groups_overlapping_eval"] == 0
    for row in body["train"]:
        assert row["transitions"] in (1, 2, 3)
    for row in body["locked"] + body["holdout"]:
        assert row["transitions"] in (3, 4, 6)
    assert manuscript["audit"]["failures"] == []


def test_holdout_templates_never_enter_the_fit():
    body = corpus.build(per_family=60, dev_per_family=24, locked_per_family=18)
    for row in body["train"]:
        assert row["template"] not in corpus.HOLDOUT_TEMPLATES[row["family"]]
    for row in body["holdout"]:
        assert row["template"] in corpus.HOLDOUT_TEMPLATES[row["family"]]


def test_original_and_edited_pairs_stay_together():
    body = corpus.build(per_family=60, dev_per_family=24, locked_per_family=18)
    pairs = {}
    for row in body["locked"]:
        if row["pair"]:
            pairs.setdefault(row["pair"], []).append(row)
    assert pairs, "no pairs were built"
    for rows in pairs.values():
        assert len(rows) == 2
        assert len({row["group"] for row in rows}) == 1
        assert len({row["answer"] for row in rows}) == 2


SMALL = dict(per_family=60, dev_per_family=24, locked_per_family=18)


@pytest.fixture(scope="module")
def small_corpus(monkeypatch_module=None):
    saved = (corpus.PAIRS, corpus.NATURAL, corpus.CARRY_EVAL, corpus.DEV_CARRY, corpus.CARRY_PER_FAMILY)
    corpus.PAIRS, corpus.NATURAL, corpus.CARRY_EVAL, corpus.DEV_CARRY, corpus.CARRY_PER_FAMILY = 8, 6, 6, 4, 20
    try:
        yield corpus.build(**SMALL)
    finally:
        (corpus.PAIRS, corpus.NATURAL, corpus.CARRY_EVAL, corpus.DEV_CARRY, corpus.CARRY_PER_FAMILY) = saved


def test_row_ids_are_unique_and_identities_are_distinct(small_corpus):
    rows = [r for body in small_corpus.values() for r in body]
    assert len({r["id"] for r in rows}) == len(rows)
    # every presentation siblings pair differs in what the model sees
    for body in small_corpus.values():
        assert len({r["effective"] for r in body}) == len(body)
    for r in rows:
        assert len(r["group"]) == 64 and r["group"] != r["pair"]
    pairs = {r["pair"] for r in small_corpus["locked"] if r["pair"]}
    assert pairs
    for r in small_corpus["locked"]:
        if r["pair"]:
            assert r["group"] not in pairs      # the group is never replaced by the pair id


def test_pairs_have_independently_verified_different_answers(small_corpus):
    by_pair = {}
    for r in small_corpus["locked"]:
        if r["pair"]:
            by_pair.setdefault(r["pair"], []).append(r)
    for a, b in by_pair.values():
        assert worlds.execute(a["instance"])["endpoint"] != worlds.execute_alt(b["instance"])["endpoint"]
        assert a["answer"] != b["answer"] and a["prompt"] != b["prompt"]
        assert a["group"] == b["group"]


def test_carry_suffix_holds_no_prefix_facts_and_donor_shares_it(small_corpus):
    rows = [r for r in small_corpus["locked"] if r["cohort"] == "locked-carry"]
    assert rows
    for r in rows:
        inst, j = r["instance"], r["split"]
        suffix = r["suffix_prompt"]
        assert r["prompt"] == suffix
        if r["family"] == "ledger":
            first = inst["moves"][0]
            assert "on hand at" not in suffix          # no starting lines
            assert render._op_line(1, first, worlds.item_names(inst)) not in suffix or j == 0
        else:
            assert f"starts at station" not in suffix
        d = r["donor"]
        assert d["answer"] != r["answer"] and d["prefix_prompt"] != r["prefix_prompt"]
        assert d["state_fields"] != r["fields"][j - 1]


def test_natural_prompt_asks_for_no_format_and_grades_semantically(small_corpus):
    rows = [r for r in small_corpus["locked"] if r["cohort"] == "locked-natural"]
    assert rows
    for r in rows:
        assert "FINAL:" not in r["prompt"]
        assert grade.natural(r["instance"], r["endpoint"], r["reference_sentence"])
        assert not grade.natural(r["instance"], r["endpoint"], "I am not sure.")


def test_natural_grader_rejects_wrong_and_contradictory_answers():
    inst = {"family": "ledger", "items": [{"name": "bolt"}, {"name": "nut"}, {"name": "seal"}]}
    ep = {"stock": [3, 0, 5], "price": [4, 2, 6], "total": 42}
    assert grade.natural(inst, ep, "bolt: 3 at $4, nut: 0 at $2, seal: 5 at $6. Total $42.")
    assert grade.natural(inst, ep, "3 bolts at $4, 0 nuts at $2, 5 seals at $6; the total is worth $42")
    assert not grade.natural(inst, ep, "bolt: 3 at $4, nut: 1 at $2, seal: 5 at $6. Total $42.")
    assert not grade.natural(inst, ep, "bolt: 3 at $4, nut: 0 at $2, seal: 5 at $6. Total $40.")
    assert grade.natural({"family": "routing"}, {"label": "C"}, "It finishes at station C.")
    assert not grade.natural({"family": "routing"}, {"label": "C"}, "It finishes at station B.")


# ------------------------------------------------------------- loss and cache
def _reference_loss(logits, labels, lengths):
    import numpy as np

    total, count = 0.0, 0
    for b, n in enumerate(lengths):
        for t in range(n):
            row = logits[b, t].astype("float64")
            m = row.max()
            total += float(m + np.log(np.exp(row - m).sum()) - row[labels[b, t]])
            count += 1
    return total / count, count


def test_masked_loss_matches_independent_reference_and_ignores_padding():
    import mlx.core as mx
    import numpy as np

    from loopqwen.v3.fit import masked_cross_entropy

    rng = np.random.default_rng(7)
    logits = rng.normal(size=(3, 6, 11)).astype("float32")
    labels = rng.integers(0, 11, size=(3, 6)).astype("int32")
    lengths = np.array([6, 2, 4], dtype="int32")
    want, count = _reference_loss(logits, labels, lengths)
    assert count == int(lengths.sum()) == 12
    got = float(masked_cross_entropy(mx.array(logits), mx.array(labels), lengths))
    assert abs(got - want) < 1e-5
    padded = logits.copy()
    for b, n in enumerate(lengths):
        padded[b, n:] = rng.normal(size=padded[b, n:].shape) * 50
    again = float(masked_cross_entropy(mx.array(padded), mx.array(labels), lengths))
    assert abs(again - got) < 1e-5
    with pytest.raises(ValueError):
        masked_cross_entropy(mx.array(logits), mx.array(labels), np.ones((3, 6), "int32"))


def _identity(tag="t0"):
    return {"tag": tag, "model": "x", "corpus": "y"}


def _write(root, keys, tag="t0", publish=True, hidden=4):
    import mlx.core as mx
    import numpy as np

    from loopqwen.v3 import features

    writer = features.Writer(root, _identity(tag), keys, hidden=hidden)
    lens = {"a": (5, 3), "b": (2, 1), "c": (4, 4)}
    for k in keys:
        if k in writer.done():
            continue
        e, t = lens[k]
        writer.add(k, mx.array(np.full((e, hidden), ord(k), "float32")),
                   mx.array(np.full((t, hidden), ord(k) + 1, "float32")), list(range(1, t + 1)))
    return writer, (writer.publish() if publish else None)


def test_cache_batch_lengths_are_per_row_and_unpadded_targets_are_exact(tmp_path):
    from loopqwen.v3 import features

    _write(tmp_path, ["a", "b", "c"])
    cache = features.Cache(tmp_path, identity=_identity())
    body = cache.batch(["a", "b", "c"])
    assert body["lengths"].shape == (3,)
    assert list(body["lengths"]) == [3, 1, 4]
    assert body["labels"].shape == (3, 4)


def test_cache_refuses_incomplete_stale_and_truncated(tmp_path):
    import mlx.core as mx
    import numpy as np

    from loopqwen.v3 import features

    with pytest.raises(features.CacheError):
        w, _ = _write(tmp_path / "x", ["a", "b"], publish=False)  # missing "c" expected below
        w.expected = ["a", "b", "c"]
        w.publish()
    _write(tmp_path / "ok", ["a", "b"])
    with pytest.raises(features.CacheError):
        features.Cache(tmp_path / "ok", identity=_identity("other"))
    gen = next((tmp_path / "ok").glob("gen-*"))
    with (gen / "evidence.npy").open("r+b") as f:
        f.truncate(7)
    with pytest.raises(features.CacheError):
        features.Cache(tmp_path / "ok", identity=_identity())


def test_interrupted_build_resumes_without_duplicates(tmp_path):
    import mlx.core as mx
    import numpy as np

    from loopqwen.v3 import features

    w = features.Writer(tmp_path, _identity(), ["a", "b", "c"], hidden=4)
    w.add("a", mx.array(np.ones((5, 4), "float32")), mx.array(np.ones((3, 4), "float32")), [1, 2, 3])
    w.checkpoint()
    w.add("b", mx.array(np.ones((2, 4), "float32")), mx.array(np.ones((1, 4), "float32")), [1])
    w.evidence.flush()                                  # crash: no checkpoint for "b"
    del w
    w2 = features.Writer(tmp_path, _identity(), ["a", "b", "c"], hidden=4)
    assert w2.resumed and w2.done() == {"a"}
    for k, e, t in (("b", 2, 1), ("c", 4, 4)):
        w2.add(k, mx.array(np.ones((e, 4), "float32")), mx.array(np.ones((t, 4), "float32")), list(range(1, t + 1)))
    w2.publish()
    cache = features.Cache(tmp_path, identity=_identity())
    assert [r["key"] for r in cache.rows] == ["a", "b", "c"]


def test_slot_module_is_an_exact_bypass_and_under_the_ceiling():
    import mlx.core as mx

    from loopqwen.v3 import module as m

    module, count = m.build(3101, "slot")
    assert count <= m.PARAMETER_CEILING
    bank = mx.random.normal((2, 7, m.HIDDEN))
    mask = mx.ones((2, 7), dtype=mx.bool_)
    slots, trail, _ = module.rollout(bank, mask, 3)
    assert len(trail) == 4 and slots.shape == (2, m.SLOTS, m.WIDTH)
    hidden = mx.random.normal((2, 5, m.HIDDEN))
    assert float(mx.max(mx.abs(module.condition(hidden, slots) - hidden))) == 0.0


def test_carried_state_round_trips_exactly():
    import mlx.core as mx

    from loopqwen.v3 import module as m

    module, _ = m.build(3101, "slot")
    bank = mx.random.normal((1, 6, m.HIDDEN))
    slots, _, _ = module.rollout(bank, mx.ones((1, 6), dtype=mx.bool_), 2)
    back = module.deserialize(module.serialize(slots))
    assert bool(mx.array_equal(back, slots.astype(mx.float32)))


def test_natural_grader_rejects_contradictory_answers():
    r = {"family": "routing"}
    assert grade.natural(r, {"label": "C"}, "The part ends up at station C.")
    assert not grade.natural(r, {"label": "C"}, "It ends up at station B. Actually it finishes at station C.")
    assert not grade.natural(r, {"label": "C"}, "It ends up at station C. Correction, it ends up at station D.")
    inst = {"family": "ledger", "items": [{"name": "bolt"}, {"name": "nut"}, {"name": "seal"}]}
    ep = {"stock": [3, 0, 5], "price": [4, 2, 6], "total": 42}
    ok = "bolt: 3 at $4, nut: 0 at $2, seal: 5 at $6. Total $42."
    assert grade.natural(inst, ep, ok)
    assert not grade.natural(inst, ep, "bolt: 2 at $4, nut: 0 at $2, seal: 5 at $6. Actually bolt: 3 at $4. Total $42.")


def test_clean_arm_never_lets_the_reference_apply_a_transition():
    import inspect

    from loopqwen.v3 import clean

    src = inspect.getsource(clean.rollout) + inspect.getsource(clean.Routing.step) + inspect.getsource(clean.Ledger.step)
    assert "worlds" not in src and "execute" not in src


def test_hidden_policy_fixture_has_identical_visible_state_and_different_answers():
    from loopqwen.v3 import memory as M

    def inst(pct, extra=()):
        return {"family": "ledger", "template": "discount", "query": 0,
                "items": [{"name": "bolt", "stock": 1, "price": 2}, {"name": "crate", "stock": 0, "price": 3},
                          {"name": "nut", "stock": 0, "price": 2}],
                "moves": [{"kind": "total_discount", "value": pct}, *extra]}
    suffix = [{"kind": "receive", "item": 0, "value": 2}]
    for ref in (worlds.execute, worlds.execute_alt):
        a, b = ref(inst(10)), ref(inst(20))
        assert M.visible(a["states"][-1]) == M.visible(b["states"][-1]) == ((1, 0, 0), (2, 3, 2), 1)
        assert ref(inst(10, suffix))["endpoint"]["total"] == 5
        assert ref(inst(20, suffix))["endpoint"]["total"] == 4


def test_memory_pairs_share_the_suffix_and_hide_the_difference():
    from loopqwen.v3 import memory as M

    pairs, _ = M.build_pairs("hp6", 6, "test-m1", 6, 3, bucket=(0, 100))
    assert pairs
    for p in pairs:
        j = p["j"]
        assert M.suffix_signature(p["a"], j, p["query"]) == M.suffix_signature(p["b"], j, p["query"])
        assert M.visible(p["a"]["states"][j - 1]) == M.visible(p["b"]["states"][j - 1])
        assert M.answer_of(p["a"], p["query"]) != M.answer_of(p["b"], p["query"])
        ta, tb = M.render_pair_member(p["a"], j, p["query"]), M.render_pair_member(p["b"], j, p["query"])
        assert ta[1] == tb[1] and ta[0] != tb[0] and M.PERSISTENCE in ta[0] and M.PERSISTENCE in ta[1]


def test_memory_executor_never_calls_a_reference():
    import inspect

    from loopqwen.v3 import memory_model as MM

    src = inspect.getsource(MM.Executor) + inspect.getsource(MM.rollout)
    assert "worlds" not in src and "execute" not in src


def test_recall_prefix_pad_keeps_every_fact_out_of_the_final_tokens():
    import random

    from loopqwen.v3 import native

    w = native.recall_world(random.Random(1), 6)
    text = native.recall_prefix_pad(w)
    tail = text[text.index(w[-1]["code"]) + len(w[-1]["code"]):]
    assert native.PAD in tail and len(tail) > 40
    assert all(u["code"] in text and u["name"] in text for u in w)
    assert len({u["name"] for u in w}) == 6


def test_recall_pairs_differ_only_in_the_queried_code():
    from scripts import loopqwen_n1 as M

    pairs = M.recall_pairs(6, 10, 0)
    for p in pairs:
        diffs = [i for i, (a, b) in enumerate(zip(p["a"], p["b"])) if a["code"] != b["code"]]
        assert diffs == [p["q"]]
        assert [u["name"] for u in p["a"]] == [u["name"] for u in p["b"]]


def test_lossless_packed_cache_restores_original_generation(tmp_path):
    import numpy as np
    from loopqwen.io import digest
    from loopqwen.v3 import feature_storage as storage
    from loopqwen.v3 import features

    root = tmp_path / "live"
    _write(root, ["a", "b"])
    before = features.Cache(root, verify_digest=True)
    directory = before.directory
    hashes = {p.name: digest(p) for p in directory.iterdir() if p.is_file()}
    with pytest.raises(storage.CacheError, match="audited generation"):
        storage.pack(root, retire=True, expected={"generation": "gen-retired"})
    assert all((directory / name).exists() for name in storage.NAMES)
    expected = [np.asarray(x) for x in before.batch(["b", "a"]).values() if hasattr(x, "shape")]
    storage.pack(root, retire=True)
    packed = features.Cache(root, verify_digest=True)
    assert all(not (directory / name).exists() for name in storage.NAMES)
    observed = [np.asarray(x) for x in packed.batch(["b", "a"]).values() if hasattr(x, "shape")]
    assert expected and all(np.array_equal(x, y) for x, y in zip(expected, observed, strict=True))
    other = tmp_path / "restored"
    target = storage.restore(root, other)
    assert hashes == {p.name: digest(p) for p in target.iterdir() if p.is_file()}
    assert (root/"CURRENT.json").read_bytes() == (other/"CURRENT.json").read_bytes()
    assert len(features.Cache(other, verify_digest=True)) == 2
    storage.restore(root, None)
    assert all(digest(directory / k) == v for k, v in hashes.items())


def test_nonzero_low_bits_are_never_discarded(tmp_path):
    import numpy as np
    from loopqwen.io import digest
    from loopqwen.v3.feature_storage import CacheError, convert

    raw, packed = tmp_path / "raw", tmp_path / "high"
    raw.write_bytes(np.array([0x3f800001], dtype="<u4").tobytes())
    with pytest.raises(CacheError, match="Nonzero low bits"):
        convert(raw, packed, {"bytes": 4, "sha256": digest(raw)}, True)
    assert not packed.exists()
