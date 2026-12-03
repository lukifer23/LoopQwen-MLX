"""Serve a trained generalist release using the evaluated native decoding policy."""

import time
from pathlib import Path


def add_command(sub):
    p = sub.add_parser(
        "generalist", help="Ask the locally trained generalist checkpoint"
    )
    p.add_argument("--weights", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt")
    group.add_argument("--prompt-file", type=Path)
    p.add_argument("--bits", type=int, choices=[4, 8, 16], default=4)
    p.add_argument("--max-tokens", type=int, default=384)


def run(args):
    from mlx_lm.generate import batch_generate
    from .generalist import load_native
    from .generate_cli import render
    from .io import digest

    if args.max_tokens < 1:
        raise ValueError("max-tokens must be positive")
    prompt = args.prompt_file.read_text() if args.prompt_file else args.prompt
    if not prompt.strip():
        raise ValueError("empty request")
    start = time.monotonic()
    model, tok = load_native(
        candidate=True,
        weights=args.weights,
        bits=None if args.bits == 16 else args.bits,
    )
    template, stop = render(tok, prompt, True)
    tok.eos_token_ids = [tok.eos_token_id, *stop]
    ids = tok.encode(template)
    loaded = time.monotonic()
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
    return dict(
        release=digest(args.weights),
        answer=raw.partition("</think>")[2].strip(),
        text=raw,
        finished=len(result.token_ids[0]) < args.max_tokens,
        generated_tokens=len(result.token_ids[0]),
        prompt_tokens=len(ids),
        load_seconds=loaded - start,
        service_seconds=time.monotonic() - loaded,
    )
