"""Serve a trained generalist release using the evaluated native decoding policy."""

import json
import sys
import time
from contextlib import nullcontext
from itertools import chain
from pathlib import Path

CALCULATOR_INSTRUCTIONS = (
    "A calculator is available. To compute an answer, return one JSON object of the form "
    '{"name":"calculate","arguments":{"steps":["expression"]}}. '
    "Each expression may use numeric literals, parentheses, arithmetic operators, and "
    "r1, r2 and so on for earlier results. The application executes the steps privately "
    "and gives the user only the final number. For a lookup, return the requested value directly."
)


def add_command(sub):
    p = sub.add_parser(
        "generalist", help="Ask the locally trained generalist checkpoint"
    )
    model = p.add_mutually_exclusive_group(required=True)
    model.add_argument(
        "--weights", type=Path, help="Trained adapter and its adjacent release manifest"
    )
    model.add_argument(
        "--base",
        action="store_true",
        help="Use the pinned ordinary-depth Base checkpoint",
    )
    model.add_argument(
        "--instruct",
        action="store_true",
        help="Use the pinned public 0.8B instruction reader at four bits",
    )
    model.add_argument(
        "--instruct-4b",
        type=Path,
        metavar="SNAPSHOT",
        help="Use the evaluated local Qwen3.5-4B-4bit instruction snapshot",
    )
    p.add_argument(
        "--direct-answer",
        action="store_true",
        help="Use the publisher's direct-answer chat template",
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt")
    group.add_argument("--prompt-file", type=Path)
    group.add_argument(
        "--requests-jsonl",
        type=Path,
        help="Read independent {id, prompt} records from this file or stdin (-), emitting one JSON answer per line",
    )
    p.add_argument(
        "--bits",
        type=int,
        choices=[4, 8, 16],
        help="Deployment precision (Base 16, rank-modulated adapters 8, other adapters 4)",
    )
    p.add_argument(
        "--single-visit",
        action="store_true",
        help="Use one physical visit at the trained weights for a within-checkpoint comparison",
    )
    p.add_argument(
        "--calculator",
        action="store_true",
        help="Execute a completed calculate action and return its computed value",
    )
    p.add_argument(
        "--describe-calculator",
        action="store_true",
        help="Describe private calculator execution in the system message and execute a completed action",
    )
    p.add_argument(
        "--check-equation",
        action="store_true",
        help="Recompute an explicit final equality when a completed scalar answer repeats its stated result",
    )
    p.add_argument(
        "--checked-retry",
        action="store_true",
        help="Sample a second answer, execute proposed arithmetic, then use the same reader to choose between completed alternatives",
    )
    p.add_argument("--max-tokens", type=int, default=384)


def requests(args):
    source = getattr(args, "requests_jsonl", None)
    if source is None:
        prompt = args.prompt_file.read_text() if args.prompt_file else args.prompt
        if not prompt.strip():
            raise ValueError("empty request")
        yield None, prompt
        return
    stream = nullcontext(sys.stdin) if source == Path("-") else source.open()
    with stream as lines:
        for number, line in enumerate(lines, 1):
            try:
                item = json.loads(line)
                if not isinstance(item, dict) or any(
                    not isinstance(item.get(key), str) or not item[key].strip()
                    for key in ("id", "prompt")
                ):
                    raise ValueError(
                        "expected an object with nonempty string id and prompt"
                    )
            except ValueError as exc:
                raise ValueError(f"Invalid request on line {number}: {exc}") from exc
            yield item["id"], item["prompt"]


def prompt_ids(tok, prompt, direct, *, describe_calculator=False):
    from .generate_cli import render

    if direct or describe_calculator:
        messages = [{"role": "user", "content": prompt}]
        if describe_calculator:
            messages.insert(0, {"role": "system", "content": CALCULATOR_INSTRUCTIONS})
        text = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=not direct,
        )
        suffix = "<think>\n\n</think>\n\n" if direct else "<think>\n"
        if not text.endswith(suffix):
            raise ValueError("Tokenizer differs from the requested chat protocol")
    else:
        text, _ = render(tok, prompt, True)
    return tok.encode(text)


def replies(args, supplied_requests=None):
    from mlx_lm.generate import batch_generate

    from . import REVISION
    from .generalist_release import (
        load_for_service,
        load_instruction_4b,
        load_instruction_q4,
    )
    from .io import digest, read

    if args.max_tokens < 1:
        raise ValueError("max-tokens must be positive")
    rows = requests(args) if supplied_requests is None else iter(supplied_requests)
    first = next(rows, None)
    if first is None:
        return
    start = time.monotonic()
    trained = args.weights is not None
    single = getattr(args, "single_visit", False)
    if single and not trained:
        raise ValueError("The single-visit diagnostic requires --weights")
    instruction = getattr(args, "instruct", False)
    larger = getattr(args, "instruct_4b", None)
    direct = getattr(args, "direct_answer", False)
    bits = args.bits or (4 if trained or instruction or larger else 16)
    if trained and args.bits is None:
        if read(args.weights.with_suffix(".json")).get("parameterization") == "rank-modulation-v1":
            bits = 8
    if instruction or larger:
        if bits != 4:
            raise ValueError("--instruct uses the evaluated four-bit checkpoint")
        model, tok, identity = (
            load_instruction_4b(larger) if larger else load_instruction_q4()
        )
    else:
        model, tok = load_for_service(
            candidate=trained,
            weights=args.weights,
            bits=None if bits == 16 else bits,
        )
        if single:
            model = model.text
        identity = digest(args.weights) if trained else REVISION
    stops = [
        tok.encode(t, add_special_tokens=False) for t in ("<|endoftext|>", "<|im_end|>")
    ]
    if stops != [[248044], [248046]]:
        raise ValueError("Tokenizer differs from the evaluated stopping policy")
    tok.eos_token_ids = [ids[0] for ids in stops]
    load_seconds = time.monotonic() - start

    def decode(ids, sampler=None):
        result = batch_generate(
            model,
            tok,
            [ids],
            sampler=sampler,
            max_tokens=args.max_tokens,
            return_token_ids=True,
            prefill_batch_size=1,
            completion_batch_size=1,
            prefill_step_size=192,
        )
        generated = result.token_ids[0]
        raw = tok.decode(generated)
        visible = raw.strip() if direct else raw.partition("</think>")[2].strip()
        return raw, visible, len(generated)

    for index, (request_id, prompt) in enumerate(chain((first,), rows)):
        begin = time.monotonic()
        described = getattr(args, "describe_calculator", False)
        ids = prompt_ids(tok, prompt, direct, describe_calculator=described)

        raw, answer, length = decode(ids)
        checked = getattr(args, "checked_retry", False)
        revision = None
        if checked:
            import mlx.core as mx
            from mlx_lm.sample_utils import make_sampler

            from .answer_revision import proposed, select

            first_seconds = time.monotonic() - begin
            start_retry = time.monotonic()
            mx.random.seed(72593 + index)
            alternative = decode(ids, make_sampler(temp=0.7, top_p=0.9))
            retry_seconds = time.monotonic() - start_retry
            start_check = time.monotonic()
            options = [tok.encode(v, add_special_tokens=False) for v in "AB"]
            if any(len(v) != 1 for v in options):
                raise ValueError("Comparison options must use one token")
            original = proposed(answer, length >= args.max_tokens)
            retry = proposed(alternative[1], alternative[2] >= args.max_tokens)
            picked = select(
                model, tok, prompt, original, retry, [v[0] for v in options]
            )
            mx.synchronize()
            revision = {
                **picked,
                "first": original[0],
                "second": retry[0],
                "ready": [original[1], retry[1]],
                "generated_tokens": [length, alternative[2]],
                "sampling_seed": 72593 + index,
                "first_seconds": first_seconds,
                "retry_seconds": retry_seconds,
                "check_seconds": time.monotonic() - start_check,
            }
            if picked["retry"]:
                raw, answer, length = alternative
        reply = {
            "release": identity,
            "bits": bits,
            "attention_layer_19_visits": 2 if trained and not single else 1,
            "answer": answer,
            "protocol": "native-direct" if direct else "thinking",
            "text": raw,
            "finished": length < args.max_tokens,
            "generated_tokens": length,
            "prompt_tokens": len(ids),
            "load_seconds": load_seconds,
            "service_seconds": time.monotonic() - begin,
        }
        if checked:
            reply["answer_selection"] = revision
        if getattr(args, "calculator", False) or described or checked:
            from .generalist_calculator import deliver

            action = deliver(reply["answer"], finished=reply["finished"])
            reply["assistant_answer"] = reply["answer"]
            reply["calculator"] = action
            reply["answer"] = action["answer"]
            reply["service_seconds"] = time.monotonic() - begin
        if getattr(args, "check_equation", False):
            from .checked_equation import check

            proof = None
            if not direct:
                checked, proof = check(raw, reply["finished"])
                if proof is not None:
                    reply["assistant_answer"] = proof["original"]
                    reply["answer"] = checked
            reply["equation_check"] = proof
            reply["service_seconds"] = time.monotonic() - begin
        if request_id is not None:
            reply["id"] = request_id
        yield reply
        load_seconds = 0.0


def run(args):
    if getattr(args, "requests_jsonl", None) is None:
        return next(replies(args))
    for reply in replies(args):
        print(json.dumps(reply, ensure_ascii=False), flush=True)
