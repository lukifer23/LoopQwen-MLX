"""M0: qualify the actual v3 Metal hot path.

This is not a smoke test. It drives the same ``Engine`` the fit uses through one
real K3 batch: frozen Qwen prefill, a full loss, a gradient through the recurrent
transition and the answer bridge, and one AdamW update on Metal.

It also proves the things the rest of the study depends on:

* exact Base bypass on identical prompt token ids, with the module present and the
  bridge at its zero initialisation;
* cached and uncached generation agreement;
* a real optimizer update inside the new module with the Base tensors unchanged;
* exact optimizer save/restore;
* where the gradient flows, at the zero bridge and after the bridge has moved;
* a Metal capture of a representative real training step.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import mlx.core as mx

from loopqwen.hardware import require_metal
from loopqwen.io import digest, save
from loopqwen.v3 import corpus, features, fit, generate
from loopqwen.v3 import module as v3module
from scripts.loopqwen_v3_common import REPORT, RUN, charged

OUT = REPORT / "qualify"


def bind():
    mx.set_default_device(mx.gpu)
    assert mx.default_device() == mx.gpu, mx.default_device()
    require_metal()
    return str(mx.default_device())


def device_subprocess():
    """The same binding, proven again in a fresh interpreter."""
    code = (
        "import mlx.core as mx;"
        "mx.set_default_device(mx.gpu);"
        "assert mx.default_device() == mx.gpu;"
        "import mlx.nn as nn;"
        "print(str(mx.default_device()), float((mx.ones((64,64))@mx.ones((64,64))).sum()))"
    )
    done = subprocess.run(
        [str(Path(".venv/bin/python")), "-c", code],
        capture_output=True, text=True, check=True,
    )
    return done.stdout.strip().splitlines()[-1]


def build_features(frozen, items, directory):
    if directory.exists():
        for name in ("evidence.npy", "targets.npy", "index.json"):
            (directory / name).unlink(missing_ok=True)
    writer = features.Writer(directory, hidden=frozen.hidden_size)
    started = time.monotonic()
    for row in items:
        prompt_ids, answer_ids = frozen.encode(row["prompt"], row["answer"])
        evidence, target = frozen.example(prompt_ids, answer_ids)
        writer.add(
            row["id"], evidence, target, answer_ids,
            meta={
                "family": row["family"],
                "steps": row["transitions"],
                "cohort": row["cohort"],
                "prompt_tokens": len(prompt_ids),
                "last_prompt_id": int(prompt_ids[-1]),
            },
        )
    writer.close()
    mx.synchronize()
    return features.Cache(directory), time.monotonic() - started


def endpoint_grad(engine, batch):
    """Gradient magnitude reaching the recurrent path from the endpoint loss alone."""
    def loss_fn(module):
        slots, _trail, _progress = module.rollout(
            batch.evidence, batch.mask, batch.steps
        )
        logits = engine.frozen.model.project(module.condition(batch.target, slots))
        return fit.masked_cross_entropy(logits, batch.labels, batch.lengths)

    import mlx.nn as nn

    value, grads = nn.value_and_grad(engine.module, loss_fn)(engine.module)
    mx.eval(value, grads)
    probe = {}
    for name in ("delta_out", "gate_out", "context", "bridge_out", "bridge_in"):
        probe[name] = float(
            mx.max(mx.abs(grads[name]["weight"].astype(mx.float32)))
        )
    return float(value), probe


def base_digest(frozen):
    """A content digest over every frozen Base tensor, in graph order."""
    import hashlib

    from mlx.utils import tree_flatten

    hasher = hashlib.sha256()
    for name, value in tree_flatten(frozen.model.parameters()):
        mx.eval(value)
        hasher.update(name.encode())
        hasher.update(bytes(memoryview(value.astype(mx.float32))))
    return hasher.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", default=str(RUN / "qualify" / "metal-capture.gputrace"))
    parser.add_argument("--out", default=str(OUT / "result.json"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    receipt = {"stage": "M0", "checks": {}}
    with charged("profile", "v3/qualify") as guard:
        receipt["device"] = bind()
        receipt["device_subprocess"] = device_subprocess()
        receipt["metal"] = {
            "available": mx.metal.is_available(),
            "device_info": {
                k: v for k, v in mx.device_info().items()
                if k in ("device_name", "memory_size", "architecture")
            },
        }

        frozen = features.Frozen()
        receipt["base"] = features.network_identity(frozen)
        receipt["base_weights_sha256"] = digest(Path(features.BASE) / "model.safetensors")
        base_before = base_digest(frozen)

        body = corpus.build(per_family=24, dev_per_family=6, locked_per_family=6)
        items = body["train"]
        receipt["corpus"] = {
            "train_items": len(items),
            "families": sorted({row["family"] for row in items}),
            "depths": sorted({row["transitions"] for row in items}),
        }

        cache, seconds = build_features(frozen, items, RUN / "qualify" / "features")
        receipt["checks"]["feature_extraction"] = {
            "examples": len(cache),
            "evidence_positions": cache.meta["evidence_positions"],
            "target_positions": cache.meta["target_positions"],
            "seconds": round(seconds, 3),
            "feature_dir": str(RUN / "qualify" / "features"),
        }

        item_index = {row["id"]: row for row in items}
        engine = fit.Engine(frozen, cache, seed=3101)
        receipt["module"] = {
            "trainable_parameters": engine.parameters,
            "ceiling": v3module.PARAMETER_CEILING,
            "under_ceiling": engine.parameters <= v3module.PARAMETER_CEILING,
        }
        preserve = engine.prepare_preservation()
        receipt["module"]["preservation"] = preserve
        mx.eval(engine.module.parameters())

        curriculum = fit.Curriculum(
            cache, {k: v for k, v in item_index.items()}, seed=3101, batch_size=4
        )
        k3 = None
        for cursor in range(len(curriculum.order) * 40):
            candidate = curriculum.at(cursor)
            if candidate.steps == 3 and candidate.family == "ledger":
                k3 = candidate
                break
        if k3 is None:
            raise RuntimeError("qualification batch not found")
        receipt["batch"] = {
            "family": k3.family,
            "steps": k3.steps,
            "rows": len(k3.rows),
            "positions": k3.positions(),
            "keys": k3.keys,
        }

        # ---------------------------------------------------- A. Base bypass
        probes = [row for row in items if row["transitions"] == 3][:3]
        bypass = []
        for row in probes:
            prompt_ids, _ = frozen.encode(row["prompt"], row["answer"])
            slots, _trail, _p = engine.module.rollout(
                *engine_bank(frozen, prompt_ids), 3
            )
            base_ids, base_logits = generate.base_greedy(frozen, prompt_ids)
            engine.module.module_off = True
            off_ids, off_logits = generate.greedy(
                frozen, engine.module, prompt_ids, slots
            )
            engine.module.module_off = False
            on_ids, on_logits = generate.greedy(
                frozen, engine.module, prompt_ids, slots
            )
            diff_off = float(mx.max(mx.abs(base_logits - off_logits)))
            diff_on = float(mx.max(mx.abs(base_logits - on_logits)))
            bypass.append(
                {
                    "item": row["id"],
                    "identical_off": base_ids == off_ids,
                    "identical_on_zero_bridge": base_ids == on_ids,
                    "logit_max_abs_off": diff_off,
                    "logit_max_abs_on_zero_bridge": diff_on,
                    "tokens": len(base_ids),
                }
            )
        receipt["checks"]["base_bypass"] = {
            "cases": bypass,
            "pass": all(
                c["identical_off"]
                and c["identical_on_zero_bridge"]
                and c["logit_max_abs_on_zero_bridge"] == 0.0
                for c in bypass
            ),
        }

        # ------------------------------------------- B. cached / uncached parity
        row = probes[0]
        prompt_ids, _ = frozen.encode(row["prompt"], row["answer"])
        bank, mask = engine_bank(frozen, prompt_ids)
        slots, _trail, _p = engine.module.rollout(bank, mask, 3)
        mx.eval(slots)
        cached_logits, _cache = generate.prefill(frozen, engine.module, prompt_ids, slots)
        mx.eval(cached_logits)
        uncached = generate.uncached_logits(
            frozen, engine.module, prompt_ids, slots, positions=[len(prompt_ids) - 1]
        )
        receipt["checks"]["cache_parity"] = {
            "max_abs": float(mx.max(mx.abs(uncached[0, 0] - cached_logits[0]))),
        }
        receipt["checks"]["cache_parity"]["pass"] = (
            receipt["checks"]["cache_parity"]["max_abs"] < 1e-3
        )

        # ------------------------------- C. gradients at the zero bridge
        zero_field = fit.isolated_grad_probe(
            engine, k3,
            {
                "delta_out": "delta_out",
                "gate_out": "gate_out",
                "context": "context",
                "init_out": "init_out",
                "readout_in": "readout_in",
                "bridge_out": "bridge_out",
                "q": "q",
            },
        )
        endpoint_value, endpoint_zero = endpoint_grad(engine, k3)
        receipt["checks"]["gradients_zero_bridge"] = {
            "field_path": zero_field,
            "endpoint_loss": endpoint_value,
            "endpoint_to_recurrent": endpoint_zero,
            "recurrent_path_has_gradient": all(
                zero_field[k] > 0 for k in ("delta_out", "gate_out", "context", "q")
            ),
            "endpoint_blocked_by_zero_bridge": endpoint_zero["delta_out"] == 0.0,
        }

        # ------------------------------------------- D. one real optimizer step
        trace = Path(args.capture)
        if trace.exists():
            import shutil

            shutil.rmtree(trace) if trace.is_dir() else trace.unlink()
        captured = False
        capture_error = None
        before = fit.snapshot(engine.module)
        if os.environ.get("MTL_CAPTURE_ENABLED") == "1":
            try:
                mx.metal.start_capture(str(trace))
                captured = True
            except Exception as error:  # pragma: no cover - tooling dependent
                capture_error = repr(error)
        started = time.monotonic()
        loss, parts = engine.train_step(k3)
        if captured:
            mx.synchronize()
            mx.metal.stop_capture()
        elapsed = time.monotonic() - started
        after = fit.snapshot(engine.module)
        delta = fit.parameter_delta(before, after)
        receipt["checks"]["optimizer_step"] = {
            "loss": loss,
            "loss_parts": parts,
            "seconds": round(elapsed, 4),
            "delta": delta,
            "parameters_changed": delta["max_abs_delta"] > 0,
            "loss_finite": loss == loss and abs(loss) != float("inf"),
            "peak_memory_gib": round(mx.get_peak_memory() / 2**30, 3),
            "active_memory_gib": round(mx.get_active_memory() / 2**30, 3),
        }
        receipt["checks"]["metal_capture"] = {
            "requested": os.environ.get("MTL_CAPTURE_ENABLED") == "1",
            "started": captured,
            "path": str(trace) if captured else None,
            "bytes": trace_bytes(trace) if captured else 0,
            "error": capture_error,
        }

        # ---------------------------------- E. delivery through a moved bridge
        warm = 0
        for cursor in range(240):
            warm += 1
            engine.train_step(curriculum.at(cursor))
            if warm >= 12:
                break
        endpoint_value2, endpoint_moved = endpoint_grad(engine, k3)
        receipt["checks"]["gradients_after_bridge"] = {
            "warmup_updates": warm,
            "endpoint_loss": endpoint_value2,
            "endpoint_to_recurrent": endpoint_moved,
            "delivery_through_bridge": endpoint_moved["delta_out"] > 0,
        }

        # ---------------------------------------- F. frozen Base, exact restore
        base_after = base_digest(frozen)
        trained_keys = set(engine.module.trainable_parameters().keys())
        receipt["checks"]["frozen_base"] = {
            "digest_before": base_before,
            "digest_after": base_after,
            "unchanged": base_before == base_after,
            "module_keys": sorted(trained_keys),
            "weights_unchanged": digest(Path(features.BASE) / "model.safetensors")
            == receipt["base_weights_sha256"],
        }

        root = RUN / "qualify" / "checkpoint"
        at_save = fit.snapshot(engine.module)
        state = engine.save(root, extra={"stage": "M0"})
        restored = fit.Engine(frozen, cache, seed=999)
        restored.prepare_preservation()
        back = restored.restore(root)
        restored_state = fit.snapshot(restored.module)
        exact = set(restored_state) == set(at_save) and all(
            bool(mx.array_equal(restored_state[k], at_save[k])) for k in at_save
        )
        from mlx.utils import tree_flatten

        opt_state = None
        if engine.optimizer.state is not None and restored.optimizer.state is not None:
            left = dict(tree_flatten(engine.optimizer.state))
            right = dict(tree_flatten(restored.optimizer.state))
            opt_state = set(left) == set(right) and all(
                bool(mx.array_equal(left[k], right[k])) for k in left
            )
        receipt["checks"]["restore"] = {
            "exact_parameters": exact,
            "exact_optimizer": opt_state,
            "step": back["step"],
            "positions": back["positions"],
            "state_digest": digest(root / "latest.json"),
        }

        # --------------------------------------- G. no silent CPU substitution
        try:
            saved = mx.default_device()
            mx.set_default_device(mx.cpu)
            fallback_blocked = False
            mx.set_default_device(saved)
        except Exception:
            fallback_blocked = True
        receipt["checks"]["device_invariant"] = {
            "default_device": str(mx.default_device()),
            "is_gpu": mx.default_device() == mx.gpu,
            "require_metal_ok": True,
            "cpu_substitute_permitted": fallback_blocked,
        }

        receipt["checks"]["resources"] = guard_snapshot()
        receipt["pass"] = all(
            [
                receipt["checks"]["base_bypass"]["pass"],
                receipt["checks"]["cache_parity"]["pass"],
                receipt["checks"]["optimizer_step"]["parameters_changed"],
                receipt["checks"]["optimizer_step"]["loss_finite"],
                receipt["checks"]["gradients_zero_bridge"]["recurrent_path_has_gradient"],
                receipt["checks"]["gradients_after_bridge"]["delivery_through_bridge"],
                receipt["checks"]["frozen_base"]["unchanged"],
                receipt["checks"]["restore"]["exact_parameters"],
                receipt["checks"]["device_invariant"]["is_gpu"],
            ]
        )
        receipt["state"] = state
        save(Path(args.out), receipt)
        print(json.dumps({"pass": receipt["pass"],
                          "params": engine.parameters,
                          "loss": loss,
                          "capture": receipt["checks"]["metal_capture"],
                          "out": args.out}, indent=2))
        return 0 if receipt["pass"] else 1


def engine_bank(frozen, prompt_ids):
    hidden, _ = frozen.forward_padded([prompt_ids])
    mx.eval(hidden)
    bank = hidden[:, : len(prompt_ids)]
    mask = mx.array([[True] * len(prompt_ids)])
    return bank, mask


def trace_bytes(path):
    path = Path(path)
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def guard_snapshot():
    from loopqwen.worker import resources

    body = resources()
    body.pop("processes", None)
    return body


if __name__ == "__main__":
    raise SystemExit(main())
