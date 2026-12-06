"""Qualify both rank corrections at zero on actual native states, answers and gradients."""

import gc
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models.cache import load_prompt_cache, make_prompt_cache, save_prompt_cache

from loopqwen.generalist import load_native
from loopqwen.generate_cli import render
from loopqwen.io import digest, save
from loopqwen.rank_modulation import build
from scripts.generalist_cache import difference
from scripts.generalist_modulation_fit import (
    DEST,
    LIMITS,
    MODES,
    PIN,
    SEEDS,
    SOURCE,
    inputs,
)
from scripts.generalist_technical_rehearsal import prepare
from scripts.middle_depth_budget import worker


def greedy(model, tokens, cache=None, limit=64):
    state = make_prompt_cache(model) if cache is None else cache
    out = []
    ids = tokens
    for _ in range(limit):
        tok = int(mx.argmax(model(mx.array([ids]), cache=state)[0, -1]))
        if tok in (248044, 248046):
            break
        out.append(tok)
        ids = [tok]
    return out


def qualify():
    rows = inputs(SEEDS[0])
    training = next(r for r in rows if r["family"] == "school-program")
    document = Path("examples/procedure/matinee-booking.txt")
    questions = [
        "Can a tour of 66 people be admitted as one party? Reply YES or NO.",
        "Which pickup desk should the tour use? Give just the name.",
    ]
    result = {}
    with worker(
        "profile", "rank-modulation-qualification", root=DEST, budgets=LIMITS
    ) as guard:
        parent, tok = load_native(candidate=True, weights=SOURCE, bits=8)
        prompts = [
            tok.encode(
                render(tok, document.read_text() + "\n\n" + q, True)[0],
                add_special_tokens=False,
            )
            for q in questions
        ]
        common = next(
            (i for i, (a, b) in enumerate(zip(*prompts)) if a != b),
            min(map(len, prompts)),
        )
        prefix = prompts[0][:common]
        mx.synchronize()
        begin = time.monotonic()
        full = [parent(mx.array([ids]))[0, -1] for ids in prompts]
        mx.eval(full)
        text = [greedy(parent, ids) for ids in prompts]
        original_elapsed = time.monotonic() - begin
        del parent
        gc.collect()
        mx.clear_cache()
        for mode in MODES:
            guard()
            model, _ = build(SOURCE, mode)
            trained = dict(tree_flatten(model.trainable_parameters()))
            begin = time.monotonic()
            inspected = [model(mx.array([ids]))[0, -1] for ids in prompts]
            comparisons = [
                difference(a, b) for a, b in zip(inspected, full, strict=True)
            ]
            tokens = [greedy(model, ids) for ids in prompts]
            same_output = tokens == text
            job_seconds = time.monotonic() - begin
            forks = []
            with TemporaryDirectory() as tmp:
                cache = make_prompt_cache(model)
                model.hidden(mx.array([prefix]), cache=cache)
                mx.eval([c.state for c in cache])
                file = Path(tmp) / "prefix.safetensors"
                save_prompt_cache(str(file), cache)
                identity = digest(file)
                for ids in prompts:
                    restored = load_prompt_cache(str(file))
                    alternate = load_prompt_cache(str(file))
                    suffix = ids[common:]
                    at = model(mx.array([suffix]), cache=restored)[0, -1]
                    repeat = model(mx.array([suffix]), cache=alternate)[0, -1]
                    check = difference(at, repeat)
                    fork_text = greedy(model, suffix, load_prompt_cache(str(file)))
                    forks.append(
                        {
                            "restore": check,
                            "fresh": difference(at, model(mx.array([ids]))[0, -1]),
                            "fork_ids": fork_text,
                            "document_state_sha256": identity,
                        }
                    )
                    if check["max_absolute"] or digest(file) != identity:
                        raise ValueError("Fork changed an independently restored state")
            model.train()
            compute = prepare(model)
            mx.synchronize()
            begin = time.monotonic()
            loss, grad, _ = compute(training)
            pairs = dict(tree_flatten(grad))
            norm = mx.sqrt(sum(mx.sum(mx.square(v)) for v in pairs.values()))
            mx.eval(loss, norm)
            grad_seconds = time.monotonic() - begin
            passed = (
                same_output
                and all(v["max_absolute"] == 0 for v in comparisons)
                and set(pairs) == set(trained)
                and bool(mx.isfinite(norm))
                and float(norm) > 0
                and all(v["fresh"]["matches_top_token"] for v in forks)
            )
            result[mode] = {
                "passed": passed,
                "parameters": sum(v.size for v in trained.values()),
                "parent_logits": comparisons,
                "greedy_matches": same_output,
                "forks": forks,
                "document_seconds": job_seconds,
                "actual_training_loss": float(loss),
                "gradient_norm": float(norm),
                "gradient_seconds": grad_seconds,
                "peak_mlx_bytes": mx.get_peak_memory(),
            }
            del (
                model,
                trained,
                grad,
                pairs,
                compute,
                inspected,
                cache,
                alternate,
                restored,
                at,
                repeat,
            )
            gc.collect()
            mx.clear_cache()
        save(
            DEST / "qualification.json",
            {
                "passed": all(r["passed"] for r in result.values()),
                "registration": digest(PIN),
                "document": digest(document),
                "questions": questions,
                "prompt_ids": prompts,
                "common_tokens": len(prefix),
                "original_ids": text,
                "original_answers": [tok.decode(v) for v in text],
                "parent_document_seconds": original_elapsed,
                "modes": result,
            },
        )
    if not all(r["passed"] for r in result.values()):
        raise ValueError(
            "Native qualification failed; inspect full logits and model outputs"
        )


if __name__ == "__main__":
    qualify()
