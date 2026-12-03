"""Serve a trained generalist release using the evaluated native decoding policy."""

import json
import sys
import time
from contextlib import nullcontext
from itertools import chain
from pathlib import Path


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
        help="Deployment precision (adapter default 4, Base default 16)",
    )
    p.add_argument(
        "--single-visit",
        action="store_true",
        help="Use one physical visit at the trained weights for a within-checkpoint comparison",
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


def replies(args):
    from mlx_lm.generate import batch_generate

    from . import REVISION
    from .generalist_release import load_for_service
    from .generate_cli import render
    from .io import digest

    if args.max_tokens < 1:
        raise ValueError("max-tokens must be positive")
    rows = requests(args)
    first = next(rows, None)
    if first is None:
        return
    start = time.monotonic()
    trained = args.weights is not None
    single = getattr(args, "single_visit", False)
    if single and not trained:
        raise ValueError("The single-visit diagnostic requires --weights")
    bits = args.bits or (4 if trained else 16)
    model, tok = load_for_service(
        candidate=trained,
        weights=args.weights,
        bits=None if bits == 16 else bits,
    )
    if single:
        model = model.text
    identity = digest(args.weights) if trained else REVISION
    load_seconds = time.monotonic() - start
    for request_id, prompt in chain((first,), rows):
        begin = time.monotonic()
        template, stop = render(tok, prompt, True)
        tok.eos_token_ids = [tok.eos_token_id, *stop]
        ids = tok.encode(template)
        result = batch_generate(
            model,
            tok,
            [ids],
            max_tokens=args.max_tokens,
            return_token_ids=True,
            prefill_batch_size=1,
            completion_batch_size=1,
            prefill_step_size=192,
        )
        raw = tok.decode(result.token_ids[0])
        reply = {
            "release": identity,
            "bits": bits,
            "attention_layer_19_visits": 2 if trained and not single else 1,
            "answer": raw.partition("</think>")[2].strip(),
            "text": raw,
            "finished": len(result.token_ids[0]) < args.max_tokens,
            "generated_tokens": len(result.token_ids[0]),
            "prompt_tokens": len(ids),
            "load_seconds": load_seconds,
            "service_seconds": time.monotonic() - begin,
        }
        if request_id is not None:
            reply["id"] = request_id
        yield reply
        load_seconds = 0.0


def run(args):
    if getattr(args, "requests_jsonl", None) is None:
        return next(replies(args))
    for reply in replies(args):
        print(json.dumps(reply, ensure_ascii=False), flush=True)
