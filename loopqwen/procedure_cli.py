"""Versioned, source-open decision documents. Revisions are immutable UTF-8 artifacts."""

import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path

from .data.procedure import HEADER, execute
from .data import rulebook


def add_commands(parser):
    p = parser.add_parser(
        "procedure", help="Store and query immutable procedure editions"
    )
    p.add_argument("--store", type=Path)
    sub = p.add_subparsers(dest="operation", required=True)
    for verb in ("ingest", "revise"):
        action = sub.add_parser(verb)
        action.add_argument("document", type=Path)
        action.add_argument("--representation", choices=("text", "calendar"),
                            help="Store the text or compile a supported UTC shift handoff to deadlines. Revisions inherit their parent's representation.")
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
    for verb in ("write-state", "read-state"):
        state = sub.add_parser(verb)
        state.add_argument("state", type=Path)
        if verb == "write-state":
            state.add_argument("document", type=Path)
        else:
            state.add_argument("question")
            state.add_argument("--expected-sha")
            state.add_argument(
                "--stepwise-signals",
                action="store_true",
                help="Carry the generated station into each subsequent signal request",
            )
        state.add_argument("--depth", choices=[1, 2], type=int, required=True)
        state.add_argument("--weights", type=Path, required=True)
        state.add_argument("--base", type=Path, required=True)
    g = sub.add_parser("git-parent", help="Read a file at an ordered merge parent")
    g.add_argument("repo", type=Path)
    g.add_argument("revision")
    g.add_argument("rank", type=int, choices=[1, 2])
    g.add_argument("path")
    q = sub.add_parser("ask")
    q.add_argument("revision")
    q.add_argument("question")
    diff = sub.add_parser("compare")
    diff.add_argument("before")
    diff.add_argument("after")
    diff.add_argument("question")
    for action in (q, diff):
        action.add_argument(
            "--reader",
            choices=(
                "executable",
                "bm25-base",
                "generalist",
                "generalist-chat",
                "exhibit-examples",
                "exhibit-aligned",
                "exhibit-grounded",
            ),
            default="executable",
        )
        action.add_argument(
            "--base", type=Path, default=Path("exports/standalone-middle-576/base")
        )
        chat_weights = action.add_mutually_exclusive_group()
        chat_weights.add_argument(
            "--weights",
            type=Path,
            help="Trained eight-bit generalist release. The chat reader uses ordinary BF16 Base when omitted",
        )
        chat_weights.add_argument("--instruct-4b", type=Path, metavar="SNAPSHOT",
                                  help="Use the evaluated local four-bit 4B instruction reader")
        action.add_argument(
            "--calculator",
            action="store_true",
            help="Execute the chat reader's completed calculate action against its generated operands",
        )
        action.add_argument("--checked-retry", action="store_true",
                            help="Sample and check a second reply to the stored edition with the same generalist reader")
        action.add_argument("--describe-calculator", action="store_true",
                            help="Describe private calculator execution to the chat reader")
        action.add_argument("--direct-answer", action="store_true",
                            help="Use the chat reader's thinking-disabled template")
        action.add_argument(
            "--check-equation",
            action="store_true",
            help="Recompute the chat reader's explicit arithmetic when it matches a scalar reply",
        )
        action.add_argument(
            "--max-tokens",
            type=int,
            help="Generation allowance for chat (default 384) or the grounded exhibit reader (default 192)",
        )
        action.add_argument(
            "--calculation-cache",
            type=Path,
            help="Save and reuse grounded programs for direct one-cell amendments",
        )
        action.add_argument(
            "--example-index",
            type=Path,
            help="SQLite index of worked exhibit questions",
        )


def artifact(store, revision, *, require_text=True):
    if not re.fullmatch("[0-9a-f]{64}", revision):
        raise ValueError("expected a complete revision SHA-256")
    body = (store / (revision + ".json")).read_bytes()
    if hashlib.sha256(body).hexdigest() != revision:
        raise ValueError("revision failed content verification")
    document = json.loads(body)
    if require_text and "text" not in document:
        raise ValueError("This reader needs the source text. Compiled calendar revisions support the executable reader.")
    return document, len(body)


def ingest(store, document, parent=None, *, representation=None):
    start = time.perf_counter()
    if parent:
        prior, _ = artifact(store, parent, require_text=False)
        if representation is None:
            representation = "text" if "text" in prior else "calendar"
    raw = document.read_text(encoding="utf-8")
    if representation == "calendar":
        from .calendar_policy import compile_schedule

        record = {"version": 2, "parent": parent, "calendar": compile_schedule(raw)}
    elif representation in (None, "text"):
        record = {"version": 1, "parent": parent, "text": raw}
    else:
        raise ValueError(f"Unknown document representation: {representation}")
    body = json.dumps(
        record,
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
            artifact(store, revision, require_text=False)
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
    money = r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)"
    ask = re.fullmatch(
        rf"Store ([\w-]+), offer ({money}) (dollars|cents)(?:, (certified))?",
        question,
        re.I,
    )
    if ask is None:
        return None

    def cents(n, unit):
        return int(n.replace(",", "")) * (100 if unit.lower() == "dollars" else 1)

    headers = {
        "Purchasing handbook. Constructed policy for two fictional stores.",
        "Invented purchasing policy. Subtract all requirements and deductions from expected proceeds. Accept offers at or below the cap.",
    }
    active = {}
    touched = set()
    withdrawn = set()
    waivers = []
    evidence = []
    store = ask[1].casefold()
    for line in document.splitlines():
        if not line.strip() or line in headers:
            continue
        if m := CLAUSE.fullmatch(line):
            key, owner, kind, amount, unit, role = m.groups()
            if key in touched or not re.fullmatch(money, amount):
                return None
            touched.add(key)
            active[key] = (owner.casefold(), kind, cents(amount, unit), role, line)
        elif m := re.fullmatch(r"Withdraw \[([\w.-]+)\]\.", line):
            key = m[1]
            if key not in active or key in withdrawn:
                return None
            withdrawn.add(key)
            if active[key][0] == store:
                evidence.extend([active[key][-1], line])
        elif m := re.fullmatch(
            r"\[([\w.-]+)\] For certified vehicles at Store ([\w-]+), waive \[([\w.-]+)\]\.",
            line,
        ):
            key, owner, target = m.groups()
            if (
                key in touched
                or target not in active
                or active[target][0] != owner.casefold()
                or active[target][1] == "expects"
            ):
                return None
            touched.add(key)
            waivers.append((owner.casefold(), key, target, line))
        else:
            return None
    excluded = set(withdrawn)
    used_waivers = []
    if ask[4]:
        for owner, key, target, line in waivers:
            if owner == store and target not in withdrawn:
                excluded.add(target)
                used_waivers.append(key)
                evidence.extend([active[target][-1], line])
    clauses = {k: c for k, c in active.items() if c[0] == store and k not in excluded}
    proceeds = [c for c in clauses.values() if c[1] == "expects"]
    if len(proceeds) != 1 or len({c[3] for c in clauses.values()}) != len(clauses):
        return None
    operands = [c[2] if c[1] == "expects" else -c[2] for c in clauses.values()]
    cap = sum(operands)
    offer = cents(ask[2], ask[3])
    return dict(
        cap_cents=cap,
        offer_cents=offer,
        action="accept" if offer <= cap else "decline",
        margin_cents=cap - offer,
        clauses=[*clauses, *used_waivers],
        operands_cents=operands,
        rationale=f"The signed clauses total {cap} cents. The offer is {offer} cents.",
        evidence=[c[-1] for c in clauses.values()] + evidence,
    )


def answer(store, revision, question):
    start = time.perf_counter()
    body, size = artifact(store, revision, require_text=False)
    doc = body.get("text")
    result = None
    if "calendar" in body:
        from .calendar_policy import answer as calendar_answer

        value = calendar_answer(body["calendar"], question)
        if value != "UNKNOWN":
            result = {"value": value}
    elif doc.startswith(HEADER):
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
    elif doc.startswith(rulebook.INTRO):
        result = rulebook.answer(doc, question)
    else:
        result = policy(doc, question)
    return dict(
        revision=revision,
        question=question,
        result=result,
        status="answered" if result is not None else "unsupported",
        source_open=doc is not None,
        artifact_bytes=size,
        seconds=time.perf_counter() - start,
    )


def run(args):
    if args.operation in ("write-state", "read-state"):
        from .procedure_depth import command

        return command(args)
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
        return ingest(args.store, args.document, getattr(args, "parent", None),
                      representation=getattr(args, "representation", None))
    revisions = (
        [args.revision] if args.operation == "ask" else [args.before, args.after]
    )
    reader = getattr(args, "reader", "executable")
    if (
        getattr(args, "calculation_cache", None) is not None
        and reader != "exhibit-grounded"
    ):
        raise ValueError("--calculation-cache requires the exhibit-grounded reader")
    if reader != "generalist-chat" and (
        getattr(args, "calculator", False)
        or getattr(args, "describe_calculator", False)
        or getattr(args, "direct_answer", False)
        or getattr(args, "instruct_4b", None) is not None
        or getattr(args, "checked_retry", False)
        or getattr(args, "check_equation", False)
        or (
            getattr(args, "max_tokens", None) is not None
            and reader != "exhibit-grounded"
        )
    ):
        raise ValueError(
            "Chat decoding and calculator options require the generalist chat reader"
        )
    if reader == "generalist-chat":
        from .procedure_generalist import chat_revisions

        results = chat_revisions(
            args.store,
            revisions,
            args.question,
            args.weights,
            384 if args.max_tokens is None else args.max_tokens,
            args.check_equation,
            calculator=getattr(args, "calculator", False),
            describe_calculator=getattr(args, "describe_calculator", False),
            checked_retry=getattr(args, "checked_retry", False),
            direct=getattr(args, "direct_answer", False),
            instruct_4b=getattr(args,"instruct_4b",None),
        )
    elif reader == "generalist":
        from .procedure_generalist import read_revisions

        results = read_revisions(args.store, revisions, args.question, args.weights)
    elif reader == "exhibit-grounded":
        from .exhibit_agreement import read_revisions

        if args.example_index is None:
            raise ValueError("The grounded exhibit reader requires --example-index")
        results = read_revisions(
            args.store,
            revisions,
            args.question,
            args.example_index,
            args.weights,
            192 if args.max_tokens is None else args.max_tokens,
            calculation_cache=getattr(args, "calculation_cache", None),
        )
    elif reader in {"exhibit-examples", "exhibit-aligned"}:
        from .exhibit_alignment import ask as aligned
        from .exhibit_retrieval import ask as nearest
        from .exhibit_retrieval import read_revisions

        if args.example_index is None:
            raise ValueError("The worked exhibit reader requires --example-index")
        results = read_revisions(
            args.store,
            revisions,
            args.question,
            args.example_index,
            reader=aligned if reader == "exhibit-aligned" else nearest,
        )
    elif reader == "bm25-base":
        from . import procedure_retrieval

        results = [
            procedure_retrieval.answer(args.store, rev, args.question, args.base)
            for rev in revisions
        ]
    else:
        results = [answer(args.store, rev, args.question) for rev in revisions]
    return results[0] if args.operation == "ask" else results
