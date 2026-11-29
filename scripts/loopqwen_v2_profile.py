"""Disposable native qualification against update 576. Never initializes a study fit."""

from dataclasses import replace
from time import monotonic
import argparse
import math

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from loopqwen.io import save, digest, read
from loopqwen.v2 import install, PARENT
from scripts.loopqwen_v2_common import charged, parent, SEED, RUN, REPORT, SPEC
from scripts.middle_depth_fit import checkpoint, restore, tensors

FOLDER = RUN / "qualification"
PROMPT = "The service ledger shows 48 hours booked, with 17 hours cancelled. How many hours remain booked?"
ANSWER = "31 hours."


def rms(x):
    return mx.sqrt(mx.mean(mx.square(x.astype(mx.float32)))).item()


def relative(a, b):
    return rms(a.astype(mx.float32) - b.astype(mx.float32)) / max(rms(b), 1e-9)


def objective(model, ids, labels, start, depth):
    state = list(model.block_states(ids, depth))[-1]
    logits = model.project(model.suffix(state)[:, start:])[0]
    return nn.losses.cross_entropy(logits.astype(mx.float32), labels).mean()


def qualification(replay):
    path = FOLDER / "restart"
    with charged("profile", "restart" if replay else "initialization") as guard:
        assistant = parent()
        tok, model = assistant.tokenizer, assistant._tool_model
        p = tok.encode(PROMPT, add_special_tokens=False)
        y = tok.encode(ANSWER, add_special_tokens=False)
        ids = mx.array([p + y[:-1]])
        model.span = replace(model.span, passes=1)
        refs = model(ids)
        mx.eval(refs)
        install(model, 2, SEED)
        pars = dict(tree_flatten(model.trainable_parameters()))
        count = sum(v.size for v in pars.values())
        assert 0 < count <= 3_000_000 and all(
            k.startswith("merge_visits.") or k.endswith(("lora_a", "lora_b"))
            for k in pars
        )
        opt = optim.AdamW(learning_rate=0.001)
        ident = dict(
            seed=SEED,
            donor="base",
            parent=PARENT,
            registration=digest(SPEC),
            order=[PROMPT, ANSWER],
            probe=digest(__import__("pathlib").Path(__file__)),
        )
        if replay:
            step, log = restore(path, model, opt, ident)
            assert step == 1
            proof = read(FOLDER / "transition.json")
            assert digest(FOLDER / "next-gradient.safetensors") == proof["gradient"]
            gradient = tree_unflatten(
                list(mx.load(str(FOLDER / "next-gradient.safetensors")).items())
            )
            opt.update(model, gradient)
            cur = dict(
                tree_flatten({"model": model.trainable_parameters(), "opt": opt.state})
            )
            ref = mx.load(str(FOLDER / "reference.safetensors"))
            assert cur.keys() == ref.keys() and all(
                mx.array_equal(v, ref[k]).item() for k, v in cur.items()
            )
            save(
                REPORT / "restart.json",
                dict(
                    passed=True,
                    tensors=len(cur),
                    step=step + 1,
                    gradient=proof["gradient"],
                    state=digest(path / "step-0001/state.json"),
                ),
            )
            return
        records = []
        for k in (1, 2):
            model.span = replace(model.span, passes=k)
            events = []
            full = model.project(
                model.hidden(
                    ids, observer=lambda event, visit, x: events.append([event, visit])
                )
            )
            error = mx.max(mx.abs(refs - full)).item()
            cache = model.make_cache()
            actual = []
            for first, last in ((0, 7), (7, ids.size - 1), (ids.size - 1, ids.size)):
                actual.append(model(ids[:, first:last], cache))
                mx.eval(actual[-1])
                guard()
            chunk = relative(mx.concatenate(actual, axis=1), full)
            incremental = relative(actual[-1], full[:, -1:])
            causal = relative(model(ids[:, :7]), full[:, :7])
            offsets = {
                str(site): s.offset
                for site, s in cache.slots.items()
                if hasattr(s, "offset")
            }
            assert all(o == ids.size for o in offsets.values())
            assert (
                len(cache.slots)
                == len({id(x) for x in cache.slots.values()})
                == 20 + 4 * k
            )
            assert [x for e, x in events if e == "exit"] == list(range(k))
            assert error == 0 and max(chunk, incremental, causal) < 0.05, (
                k,
                error,
                chunk,
                incremental,
                causal,
            )
            model.train()
            started = monotonic()
            value, grad = nn.value_and_grad(model, objective)(
                model, ids, mx.array(y), len(p) - 1, k
            )
            grad, norm = optim.clip_grad_norm(grad, 1)
            assert math.isfinite(value.item()) and 0 < norm.item() < math.inf
            records.append(
                dict(
                    depth=k,
                    visit_events=events,
                    physical_slots=len(cache.slots),
                    offsets=offsets,
                    initial_logit_max_error=error,
                    chunk_relative_rms=chunk,
                    incremental_relative_rms=incremental,
                    causal_relative_rms=causal,
                    gradient_norm=norm.item(),
                    loss=value.item(),
                    seconds=monotonic() - started,
                )
            )
            model.eval()
        guard(force=True)
        opt.update(model, grad)
        mx.eval(model.trainable_parameters(), opt.state)
        corrected = model(ids)
        model.span = replace(model.span, passes=1)
        effect = rms(corrected - model(ids))
        assert effect > 0
        checkpoint(path, model, opt, 1, ident, records, SEED, 2)
        model.span = replace(model.span, passes=2)
        model.train()
        _, grad = nn.value_and_grad(model, objective)(
            model, ids, mx.array(y), len(p) - 1, 2
        )
        grad, _ = optim.clip_grad_norm(grad, 1)
        tensors(FOLDER / "next-gradient.safetensors", grad)
        opt.update(model, grad)
        tensors(
            FOLDER / "reference.safetensors",
            {"model": model.trainable_parameters(), "opt": opt.state},
        )
        save(
            FOLDER / "transition.json",
            dict(gradient=digest(FOLDER / "next-gradient.safetensors")),
        )
        save(
            REPORT / "architecture.json",
            dict(
                passed=True,
                seed=SEED,
                parent=PARENT,
                qualification_only=True,
                positions=ids.size,
                parameters=count,
                tensors=list(pars),
                peak_bytes=mx.get_peak_memory(),
                post_update_k2_minus_k1_logit_rms=effect,
                depths=records,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restart", action="store_true")
    qualification(parser.parse_args().restart)
