"""Execute and generate local signal rulebooks with independently editable transitions."""

from itertools import product
import random
import re

INTRO = (
    "This workshop defines its own signals. Each signal changes the current station. "
    "The latest rule for a signal supersedes its previous rule."
)
STATES = ("A", "B", "C")
WORDS = (
    "amber",
    "brisk",
    "coral",
    "drift",
    "frost",
    "gale",
    "jade",
    "linen",
    "moss",
    "opal",
    "pine",
    "reed",
    "rust",
    "sage",
    "tide",
    "vine",
)


def execute(doc, start, operations):
    routes = {}
    for line in doc.splitlines():
        if not line.startswith("On "):
            continue
        match = re.fullmatch(r"On (\w+): (.+)\.", line)
        if not match:
            raise ValueError("invalid rule clause")
        word, fields = match.groups()
        pairs = [
            re.fullmatch(r"([A-H]) becomes ([A-H])", part)
            for part in fields.split("; ")
        ]
        if any(m is None for m in pairs):
            raise ValueError("invalid transition")
        table = {m[1]: m[2] for m in pairs}
        alphabet = set("ABCDEFGH"[: len(pairs)])
        if set(table) != alphabet or set(table.values()) != alphabet:
            raise ValueError("invalid permutation in rulebook")
        routes[word] = table
    path = [start]
    for op in operations:
        path.append(routes[op][path[-1]])
    return path


def parse_request(question):
    match = re.fullmatch(
        r"Start at ([A-H])\. Apply (\w+(?: then \w+)*)\. Where do you finish\?(?:\nFINAL:)?",
        question.strip(),
    )
    if not match:
        return None
    return match[1], match[2].split(" then ")


def answer(document, question):
    lines = document.splitlines()
    if (
        not lines
        or lines[0] != INTRO
        or any(not line.startswith("On ") for line in lines[1:])
    ):
        return None
    parsed = parse_request(question)
    if parsed is None:
        return None
    start, operations = parsed
    try:
        path = execute(document, start, operations)
    except (ValueError, KeyError):
        return None
    latest = {line.split()[1].removesuffix(":"): line for line in lines[1:]}
    return dict(
        value=path[-1],
        path=path,
        evidence=[latest[k] for k in dict.fromkeys(operations)],
    )


def world(split, index, depth, states=STATES):
    n = len(states)
    rng = random.Random(f"p2/{split}/{index}")
    names = rng.sample(WORDS, 2)
    tables = [rng.sample(states, n) for _ in range(2)]
    target = rng.randrange(2)
    changes = [t[:] for t in tables]
    a, b = rng.sample(range(n), 2)
    changes[target][a], changes[target][b] = changes[target][b], changes[target][a]
    order = rng.sample(range(2), 2)
    inputs = [rng.sample(range(n), n) for _ in names]

    def line(j, table):
        entries = [f"{states[k]} becomes {table[k]}" for k in inputs[j]]
        return f"On {names[j]}: " + "; ".join(entries) + ".\n"

    original = INTRO + "\n" + "".join(line(j, tables[j]) for j in order)
    docs = [original, original + line(target, changes[target])]
    # Source is frozen first. Enroll one changed and one preserved future request.
    forks = {True: [], False: []}
    for start, ops in product(range(n), product(range(2), repeat=depth)):
        paths = []
        for e in (0, 1):
            table = (tables, changes)[e]
            path = [states[start]]
            for op in ops:
                path.append(table[op][states.index(path[-1])])
            if path != execute(docs[e], states[start], [names[o] for o in ops]):
                raise ValueError("rendered program disagrees with indexed execution")
            paths.append(path)
        forks[paths[0][-1] != paths[1][-1]].append((start, ops, paths))
    if not forks[True]:
        return world(split, index + 1000000, depth, states)
    requests = [rng.choice(forks[True]), rng.choice(forks[False])]
    rng.shuffle(requests)
    queries = []
    for start, ops, _ in requests:
        signals = " then ".join(names[j] for j in ops)
        queries.append(
            f"Start at {states[start]}. Apply {signals}. Where do you finish?\nFINAL:"
        )
    return dict(
        id=f"{split}-{index}-{depth}",
        documents=docs,
        questions=queries,
        answers=[[p[e][-1] for _, _, p in requests] for e in (0, 1)],
        paths=[[p[e] for _, _, p in requests] for e in (0, 1)],
        rules=[tables, changes],
        signals=names,
        changed_signal=names[target],
        depth=depth,
    )
