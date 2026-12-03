"""Compare standalone slot amendment, full-source rebuild and exact-boundary replay."""

import tempfile
import time
from pathlib import Path
import mlx.core as mx
from mlx_lm.models.cache import load_prompt_cache, save_prompt_cache
from loopqwen import episodic as mem
from loopqwen.io import read, save, digest
from loopqwen.v3 import features
from scripts.procedure_attempts import ROOT, OUT, BUDGET
from scripts.procedure_fit import RELEASE
from scripts.middle_depth_budget import worker


def run(f, guard):
    text, tok = f.text, f.tokenizer
    delta = RELEASE / "bank-paired.safetensors"
    sha = digest(delta)
    writer = mem.EpisodicWriter(f.hidden_size)
    writer.load_weights(str(delta))
    writer.eval()
    records = []
    for world in read(ROOT / "development.json")[:16]:
        before, after = world["documents"]
        assert after.startswith(before)
        old, new = tok.encode(before), tok.encode(after)
        # A source edit can change tokenization immediately before the textual edit.
        common = next(
            (i for i, (x, y) in enumerate(zip(old, new)) if x != y),
            min(len(old), len(new)),
        )
        boundary = common // mem.CHUNK * mem.CHUNK
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = text.make_cache()
            prefix = writer(mem.middle_rows(text, new[:boundary], cache=cache))
            mx.eval(prefix)
            save_prompt_cache(str(root / "prefix.safetensors"), cache[:12])
            mem.publish_bank(root / "boundary.safetensors", prefix, sha)
            old_bank = writer(mem.middle_rows(text, old))
            mem.publish_bank(root / "old.safetensors", old_bank, sha)
            original = digest(root / "old.safetensors")
            reference = None
            for mode in ("rebuild", "boundary-replay", "standalone-amendment"):
                start = time.perf_counter()
                if mode == "rebuild":
                    bank = writer(mem.middle_rows(text, new))
                elif mode == "boundary-replay":
                    c = load_prompt_cache(str(root / "prefix.safetensors"))
                    state = mem.restore_bank(root / "boundary.safetensors", sha)
                    bank = writer(
                        mem.middle_rows(text, new[boundary:], cache=c), bank=state
                    )
                else:
                    state = mem.restore_bank(root / "old.safetensors", sha)
                    bank = writer(
                        mem.middle_rows(text, tok.encode(after[len(before) :])),
                        bank=state,
                    )
                mx.eval(bank)
                path = root / (mode + ".safetensors")
                h = mem.publish_bank(path, bank, sha)
                update_sec = time.perf_counter() - start
                if reference is None:
                    reference = bank
                changed = int(mx.sum(bank != reference))
                if mode == "boundary-replay" and changed:
                    raise ValueError("restored chunk boundary changed BF16 slots")
                preds = [
                    mem.generate(text, tok, writer, bank, tok.encode(q))
                    for q in world["questions"]
                ]
                records.append(
                    dict(
                        id=world["id"],
                        mode=mode,
                        common_ids=common,
                        checkpoint_token=boundary,
                        boundary_storage=(root / "prefix.safetensors").stat().st_size
                        + (root / "boundary.safetensors").stat().st_size
                        if mode == "boundary-replay"
                        else 0,
                        output_sha=h,
                        bank_bytes=path.stat().st_size,
                        edit_seconds=update_sec,
                        different_values=changed,
                        predictions=preds,
                        correct=[
                            p["text"].strip() == g
                            for p, g in zip(preds, world["answers"][1])
                        ],
                    )
                )
                guard()
            if digest(root / "old.safetensors") != original:
                raise ValueError("old edition changed")
    save(OUT / "amendment.json", records)


if __name__ == "__main__":
    with worker("procedure", "amendment", root=OUT, budgets=BUDGET) as guard:
        run(features.Frozen(), guard)
