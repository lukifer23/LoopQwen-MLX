"""Read a versioned rulebook with one frozen generalist using six-token completion."""

import time

from .io import digest


def first_line(tok, tokens):
    """Use the first token that introduces a newline, as in the rulebook study."""
    for i in range(1, len(tokens) + 1):
        text = tok.decode(tokens[:i])
        if "\n" in text:
            return text
    return tok.decode(tokens)


def read_revisions(store, revisions, question, weights):
    import mlx.core as mx
    from mlx_lm.generate import batch_generate

    from .generalist_release import load_for_service
    from .procedure_cli import artifact

    if weights is None:
        raise ValueError("The generalist rulebook reader requires --weights")
    prompt = question.rstrip()
    if not prompt:
        raise ValueError("Empty procedure question")
    if not prompt.endswith("\nFINAL:"):
        prompt += "\nFINAL:"
    docs = [artifact(store, revision) for revision in revisions]
    start = time.perf_counter()
    model, tok = load_for_service(candidate=True, weights=weights, bits=8)
    sha = digest(weights)
    tok.eos_token_ids = [tok.eos_token_id]
    loaded = time.perf_counter() - start
    replies = []
    for revision, (doc, size) in zip(revisions, docs, strict=True):
        begin = time.perf_counter()
        ids = tok.encode(doc["text"]) + tok.encode(prompt)
        out = batch_generate(
            model,
            tok,
            [ids],
            max_tokens=6,
            return_token_ids=True,
            prefill_batch_size=1,
            completion_batch_size=1,
            prefill_step_size=192,
        )
        mx.synchronize()
        tokens = out.token_ids[0]
        line = first_line(tok, tokens)
        pick = line.strip()
        replies.append(
            {
                "revision": revision,
                "question": question,
                "release": sha,
                "bits": 8,
                "source_open": True,
                "artifact_bytes": size,
                "request_tokens": len(ids),
                "generated_ids": tokens,
                "raw": tok.decode(tokens),
                "delivered": line,
                "result": {"value": pick} if pick in tuple("ABCDEFGH") else None,
                "status": "answered" if pick in tuple("ABCDEFGH") else "malformed",
                "load_seconds": loaded,
                "service_seconds": time.perf_counter() - begin,
            }
        )
        loaded = 0
    return replies
