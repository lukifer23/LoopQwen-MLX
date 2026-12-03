"""Check real token counts, per-visit state isolation and restored predictions for a release."""

import argparse
import tempfile
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.cache import KVCache, load_prompt_cache, save_prompt_cache

from loopqwen.generalist import load_native
from loopqwen.io import digest, save
from scripts.generalist_evaluate import serving_arm
from scripts.generalist_fit import BUDGET
from scripts.generalist_material import OUT
from scripts.middle_depth_budget import worker


def difference(a, b):
    delta = (a.astype(mx.float32) - b.astype(mx.float32)).abs()
    return {
        "max_absolute": float(delta.max()),
        "mean_absolute": float(delta.mean()),
        "matches_top_token": bool(
            mx.all(mx.argmax(a, axis=-1) == mx.argmax(b, axis=-1))
        ),
    }


def check(arm):
    release, bits = serving_arm(arm)
    if release is None:
        raise ValueError("This check requires a trained recurrent release")
    with worker("eval", "cache-" + arm, root=OUT, budgets=BUDGET) as guard:
        model, tok = load_native(candidate=True, weights=release, bits=bits)
        words = tok.encode(
            "The delivery is scheduled for Wednesday. The key is in the small blue drawer. The dispatch office opens at nine."
        )
        boundary = 16
        ids = mx.array([words[:boundary]])
        assert ids.shape == (1, boundary)
        cache = model.make_cache()
        assert len(cache) == len(model.text.layers) + 1
        assert model.layers[19] is model.layers[20] and cache[19] is not cache[20]
        full = model(ids)
        parts = []
        for i in range(boundary):
            parts.append(model(ids[:, i : i + 1], cache=cache))
        tokenwise = mx.concatenate(parts, axis=1)
        seq_cache = model.make_cache()
        direct = model(ids, cache=seq_cache)
        mx.eval(full, tokenwise, direct)
        offsets = [s.offset for s in seq_cache if isinstance(s, KVCache)]
        if set(offsets) != {boundary}:
            raise ValueError(
                f"real token count differs across attention visits: {offsets}"
            )
        audit = {
            "release": digest(release),
            "bits": bits,
            "prefix_ids": words[:boundary],
            "vocabulary": full.shape[-1],
            "full_vs_single_token": difference(full, tokenwise),
            "full_vs_one_chunk": difference(full, direct),
            "kv_offsets": offsets,
            "forks": [],
        }
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "prefix.safetensors"
            save_prompt_cache(str(p), seq_cache)
            original = digest(p)
            for question in [
                "Correction: the delivery is on Friday.",
                "What time does the dispatch office open?",
            ]:
                q = mx.array([tok.encode(question)])
                restored = load_prompt_cache(str(p))
                alternate = load_prompt_cache(str(p))
                x = model(q, cache=restored)
                y = model(q, cache=alternate)
                z = model(mx.concatenate([ids, q], axis=1))[:, boundary:]
                mx.eval(x, y, z)
                exact = difference(x, y)
                if exact["max_absolute"] or digest(p) != original:
                    raise ValueError(
                        "Restoring identical prefix bytes changed the result"
                    )
                nxt = int(mx.argmax(x[0, -1]))
                first = int(mx.argmax(model(mx.array([[nxt]]), cache=restored)[0, -1]))
                second = int(
                    mx.argmax(model(mx.array([[nxt]]), cache=alternate)[0, -1])
                )
                if first != second:
                    raise ValueError(
                        "An independent fork changed the other continuation"
                    )
                audit["forks"].append(
                    {
                        "prompt": question,
                        "prefix_bytes": p.stat().st_size,
                        "first_tokens": [nxt, first],
                        "restore_vs_restore": exact,
                        "cached_vs_full": difference(x, z),
                    }
                )
                guard()
        save(OUT / "cache" / (arm + ".json"), audit)
        print(audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    check(p.parse_args().arm)
