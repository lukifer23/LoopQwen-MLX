"""Exercise deployed trained weights through cached, uncached and shared-exit routes."""

from dataclasses import replace
from pathlib import Path
import argparse
import mlx.core as mx
from loopqwen.io import read, digest, save
from loopqwen.tool_cli import open_assistant
from scripts.loopqwen_v2_common import REPORT, charged
from scripts.loopqwen_v2_profile import relative, rms

PROBE = (
    "The amendment reduces entry permits from forty to fifteen. Return the difference. "
)


def audit(path, tag):
    with charged("verify", "trained-cache/" + tag) as guard:
        assistant = open_assistant(
            argparse.Namespace(checkpoint=path, tool_format="qwen")
        )
        model = assistant._tool_model
        tokens = assistant.tokenizer.encode(PROBE * 15, add_special_tokens=False)
        ids = mx.array([tokens])
        metrics = []
        for k in (1, 2):
            model.span = replace(model.span, passes=k)
            cache = model.make_cache()
            chunks = []
            for i in range(0, len(tokens) - 1, 48):
                chunk = ids[:, i : min(i + 48, len(tokens) - 1)]
                pieces = model.hidden(chunk, cache)
                mx.eval(pieces)
                chunks.append(pieces)
                guard()
            chunks.append(model.hidden(ids[:, -1:], cache))
            joined = mx.concatenate(chunks, axis=1)
            full = model.hidden(ids)
            shared = model.suffix(list(model.block_states(ids, k))[-1])
            exit_rms = relative(
                model.project(shared[:, -1:]), model.project(full[:, -1:])
            )
            chunk_rms = relative(joined, full)
            incremental = relative(
                model.project(chunks[-1]), model.project(full[:, -1:])
            )
            assert exit_rms == 0 and max(chunk_rms, incremental) < 0.05
            visits = {}
            if k == 2:
                for i in range(12, 16):
                    a, b = cache.slots[i, 0], cache.slots[i, 1]
                    assert a is not b
                    if hasattr(a, "offset"):
                        assert a.offset == b.offset == ids.size
                        states = zip(
                            a.keys_and_values(), b.keys_and_values(), strict=True
                        )
                    else:
                        states = ((a[index], b[index]) for index in (0, 1))
                    visits[str(i)] = [rms(ha - hb) for ha, hb in states]
                    assert all(error > 0 for error in visits[str(i)])
                delta = rms(model.project(full[:, -1:]) - first)
            else:
                first = model.project(full[:, -1:])
                mx.eval(first)
            metrics.append(
                dict(
                    k=k,
                    slots=len(cache.slots),
                    cached_hidden_relative_rms=chunk_rms,
                    incremental_logit_relative_rms=incremental,
                    shared_exit_relative_rms=exit_rms,
                    between_visit_physical_state_rms=visits,
                )
            )
        save(
            REPORT / "trained-audit" / (tag + ".json"),
            dict(
                passed=True,
                weights=digest(path / "v2.safetensors"),
                probe=PROBE,
                repeat=15,
                positions=ids.size,
                depths=metrics,
                k2_minus_k1_logit_rms=delta,
                peak_bytes=mx.get_peak_memory(),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("tag")
    a = p.parse_args()
    audit(a.bundle, a.tag)
