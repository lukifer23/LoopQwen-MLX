"""Versioned, source-open decision documents. Revisions are immutable UTF-8 artifacts."""

import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path

from .data.procedure import HEADER, execute


def add_commands(parser):
    p = parser.add_parser(
        "procedure", help="Store and query immutable procedure editions"
    )
    p.add_argument("--store", type=Path)
    sub = p.add_subparsers(dest="operation", required=True)
    for verb in ("ingest", "revise"):
        action = sub.add_parser(verb)
        action.add_argument("document", type=Path)
        if verb == "revise":
            action.add_argument("--parent", required=True)
    for verb in ("write-bank", "read-bank"):
        b = sub.add_parser(verb)
        b.add_argument("bank", type=Path)
        if verb == "write-bank":
            b.add_argument("document", type=Path)
        else:
            b.add_argument("question")
            b.add_argument("--expected-sha")
        b.add_argument("--weights", type=Path, required=True)
        b.add_argument("--base", type=Path, required=True)
    g = sub.add_parser("git-parent", help="Read a file at an ordered merge parent")
    g.add_argument("repo", type=Path)
    g.add_argument("revision")
    g.add_argument("rank", type=int, choices=[1, 2])
    g.add_argument("path")
    q = sub.add_parser("ask")
    q.add_argument("revision")
    q.add_argument("question")
    q.add_argument(
        "--reader", choices=("executable", "bm25-base"), default="executable"
    )
    q.add_argument(
        "--base", type=Path, default=Path("exports/standalone-middle-576/base")
    )
    diff = sub.add_parser("compare")
    diff.add_argument("before")
    diff.add_argument("after")
    diff.add_argument("question")


def artifact(store, revision):
    if not re.fullmatch("[0-9a-f]{64}", revision):
        raise ValueError("expected a complete revision SHA-256")
    body = (store / (revision + ".json")).read_bytes()
    if hashlib.sha256(body).hexdigest() != revision:
        raise ValueError("revision failed content verification")
    return json.loads(body), len(body)


def ingest(store, document, parent=None):
    start = time.perf_counter()
    if parent:
        artifact(store, parent)
    raw = document.read_text()
    body = json.dumps(
        {"version": 1, "parent": parent, "text": raw},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()
    revision = hashlib.sha256(body).hexdigest()
    store.mkdir(parents=True, exist_ok=True)
    target = store / (revision + ".json")
    with tempfile.NamedTemporaryFile(dir=store, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(body)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        try:
            os.link(temp, target)
        except FileExistsError:
            artifact(store, revision)
    finally:
        temp.unlink()
    return dict(
        revision=revision,
        parent=parent,
        artifact_bytes=len(body),
        seconds=time.perf_counter() - start,
    )


# Each policy clause is explicit about the store, quantity and unit. Refuse incomplete
# policies and ambiguous editions instead of filling a missing operand from another store.
CLAUSE = re.compile(
    r"^\[([\w.-]+)\] Store ([\w-]+) (expects|requires|deducts) ([\d,]+) (dollars|cents) (?:for|in) ([\w -]+)\.$"
)


def policy(document, question):
    ask = re.fullmatch(
        r"Store ([\w-]+), offer ([\d,]+) (dollars|cents)", question, re.I
    )
    if ask is None:
        return None
    store = ask[1].casefold()
    cents = lambda n, unit: (
        int(n.replace(",", "")) * (100 if unit.lower() == "dollars" else 1)
    )
    offer = cents(ask[2], ask[3])
    clauses = []
    for line in document.splitlines():
        m = CLAUSE.fullmatch(line)
        if m and m[2].casefold() == store:
            clauses.append((m[1], m[3], cents(m[4], m[5]), m[6], line))
        elif line.casefold().startswith("[") and f"] store {store} " in line.casefold():
            return None
    proceeds = [n for _, v, n, _, _ in clauses if v == "expects"]
    if len(proceeds) != 1 or len({c[3] for c in clauses}) != len(clauses):
        return None
    cap = proceeds[0] - sum(n for _, v, n, _, _ in clauses if v != "expects")
    return dict(
        cap_cents=cap,
        offer_cents=offer,
        action="accept" if offer <= cap else "decline",
        margin_cents=cap - offer,
        clauses=[c[0] for c in clauses],
        operands_cents=[c[2] if c[1] == "expects" else -c[2] for c in clauses],
        evidence=[c[4] for c in clauses],
    )


def answer(store, revision, question):
    start = time.perf_counter()
    body, size = artifact(store, revision)
    doc = body["text"]
    result = None
    if doc.startswith(HEADER):
        named = re.fullmatch(
            r"(?:Where does (\w+) finish\?|What is the final setting of (\w+)\?)",
            question,
        )
        if named:
            key = named[1] or named[2]
            value = execute(doc).get(key, "unknown")
            result = dict(
                value=value,
                evidence=[s for s in doc.splitlines() if s.startswith(key + ": ")],
            )
    else:
        result = policy(doc, question)
    return dict(
        revision=revision,
        question=question,
        result=result,
        status="answered" if result is not None else "unsupported",
        source_open=True,
        artifact_bytes=size,
        seconds=time.perf_counter() - start,
    )


def run(args):
    if args.operation in ("write-bank", "read-bank"):
        from .episodic import command

        return command(args)
    if args.operation == "git-parent":
        import subprocess

        if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", args.revision):
            raise ValueError("expected complete Git revision")
        start = time.perf_counter()
        parent = subprocess.check_output(
            [
                "git",
                "-C",
                args.repo,
                "rev-parse",
                "--verify",
                f"{args.revision}^{args.rank}",
            ],
            text=True,
        ).strip()
        obj = parent + ":" + args.path
        content = subprocess.check_output(
            ["git", "-C", args.repo, "cat-file", "blob", obj], text=True
        )
        return dict(
            revision=args.revision,
            parent=parent,
            rank=args.rank,
            path=args.path,
            content=content,
            seconds=time.perf_counter() - start,
        )
    if args.store is None:
        raise ValueError("--store is required for versioned source documents")
    if args.operation in ("ingest", "revise"):
        return ingest(args.store, args.document, getattr(args, "parent", None))
    if args.operation == "ask" and args.reader == "bm25-base":
        from . import procedure_retrieval

        return procedure_retrieval.answer(
            args.store, args.revision, args.question, args.base
        )
    if args.operation == "ask":
        return answer(args.store, args.revision, args.question)
    return [answer(args.store, v, args.question) for v in (args.before, args.after)]
