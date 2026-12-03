"""Causal prompt drafts with rollback for native hybrid decoding."""


class History:
    """Map a suffix to the most recent prior continuation with an available token."""

    def __init__(self, prompt):
        self.tokens = []
        self.ends = {}
        self.extend(prompt)

    def extend(self, tokens):
        for token in tokens:
            # A prior suffix becomes eligible when its first successor lies
            # strictly before the newly appended token.
            end = len(self.tokens) - 1
            for size in (2, 3, 4):
                if end >= size:
                    self.ends[tuple(self.tokens[end - size : end])] = end
            self.tokens.append(token)

    def draft(self, maximum):
        for size in (4, 3, 2):
            if len(self.tokens) < size:
                continue
            end = self.ends.get(tuple(self.tokens[-size:]))
            if end is not None:
                stop = min(end + maximum, len(self.tokens) - 1)
                return self.tokens[end:stop]
        return []


def greedy(model, prompt, cap, stops, *, lookup):
    """Width-one greedy verifier. The last delivered token is always pending in the cache."""
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, KVCache

    from .episodic import project

    if not prompt or cap < 1:
        raise ValueError("Expected a nonempty prompt and positive generation limit")
    cache = model.make_cache()
    if not all(isinstance(c, (KVCache, ArraysCache)) for c in cache):
        raise TypeError(
            "Prompt lookup requires native full attention and GDN histories"
        )
    head = model.text if hasattr(model, "text") else model
    hidden = model.hidden if hasattr(model, "text") else model.model
    for i in range(0, len(prompt), 192):
        h = hidden(mx.array([prompt[i : i + 192]]), cache=cache)
        if i + 192 < len(prompt):
            mx.eval([entry.state for entry in cache])
    last = int(mx.argmax(project(head, h[:, -1]), axis=-1).item())
    outputs = []
    history = History(prompt) if lookup else None
    checks = repairs = accepted_tokens = 0
    while last not in stops:
        outputs.append(last)
        if len(outputs) == cap:
            break
        if history:
            history.extend([last])
        draft = history.draft(min(4, cap - len(outputs))) if history else []
        if draft:
            saved = [
                (c, (list(c.cache), c.left_padding, c.lengths))
                if isinstance(c, ArraysCache)
                else (c, c.offset)
                for c in cache
            ]
        block = [last, *draft]
        predicted = mx.argmax(model(mx.array([block]), cache=cache), axis=-1)[
            0
        ].tolist()
        checks += 1
        accepted = 0
        for proposed, verified in zip(draft, predicted):
            if proposed != verified or verified in stops:
                break
            accepted += 1
        accepted_tokens += accepted
        continuation = draft[:accepted]
        outputs.extend(continuation)
        if history:
            history.extend(continuation)
        last = predicted[accepted]
        if last in stops or len(outputs) == cap:
            break
        if accepted < len(draft):
            # KV writes append behind the saved offset. Only GDN must recover
            # its prior convolution and recurrent arrays before replay.
            for c, state in saved:
                if isinstance(c, ArraysCache):
                    c.state = state
                else:
                    c.trim(c.offset - state)
            hidden(mx.array([block[: accepted + 1]]), cache=cache)
            repairs += 1
    mx.synchronize()
    return outputs, {
        "verify_calls": checks,
        "repair_calls": repairs,
        "accepted": accepted_tokens,
    }
