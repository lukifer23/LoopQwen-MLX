"""Exact cache restoration and full next-token logit comparisons at the fork."""

import tempfile
from pathlib import Path
import mlx.core as mx
from mlx_lm.models.cache import save_prompt_cache, load_prompt_cache, KVCache
from loopqwen.io import read, save
from loopqwen.procedure_depth import install_adapter, fork, write, logits, sync_cache
from loopqwen.v3.features import Frozen
from scripts.procedure_fit import RELEASE, SCHEDULES
from scripts.procedure_attempts import ROOT, OUT, BUDGET
from scripts.middle_depth_budget import worker


def run(guard):
    f = Frozen()
    install_adapter(f.text)
    f.text.load_weights(str(RELEASE / "recurrent-192.safetensors"), strict=False)
    f.text.eval()
    world = read(ROOT / "development.json")[0]
    doc = f.tokenizer.encode(world["documents"][0])
    query = f.tokenizer.encode(world["questions"][0])
    records = []
    with tempfile.TemporaryDirectory() as scratch:
        for w in (1, 2):
            original = write(f.text, doc, w, chunk=len(doc))
            sync_cache(original)
            path = Path(scratch) / f"writer{w}.safetensors"
            save_prompt_cache(str(path), original)
            restored = load_prompt_cache(str(path))
            for a, b in zip(original, restored, strict=True):
                if isinstance(a, KVCache):
                    assert a.offset == b.offset
                    x, y = a.keys_and_values(), b.keys_and_values()
                else:
                    x, y = a.cache, b.cache
                if not all(
                    bool(mx.array_equal(i, j)) for i, j in zip(x, y, strict=True)
                ):
                    raise ValueError("cache payload changed")
            for _, r in (pair for pair in SCHEDULES if pair[0] == w):
                a = logits(f.text, query, r, fork(f.text, original, w, r))
                b = logits(f.text, query, r, fork(f.text, restored, w, r))
                error = float((a - b).abs().max())
                if error:
                    raise ValueError((w, r, error))
                records.append(
                    dict(
                        writer=w,
                        reader=r,
                        max_abs=error,
                        vocabulary=a.size,
                        serialized_bytes=path.stat().st_size,
                    )
                )
                guard()
    save(OUT / "restored-logits.json", records)


if __name__ == "__main__":
    with worker("procedure", "restored-logits", root=OUT, budgets=BUDGET) as guard:
        run(guard)
