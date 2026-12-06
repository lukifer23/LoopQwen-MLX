"""Recover connected calculator programs from previously enrolled publisher training solutions."""

import argparse
import ast
import hashlib
import re
from collections import Counter, defaultdict
from fractions import Fraction

from loopqwen.calculator_tool import execute
from loopqwen.io import digest, read, save
from scripts.audit_gsm_equations import amount
from scripts.generalist_calculator_data import PIN as PREVIOUS_PIN
from scripts.generalist_calculator_data import TRAIN as PREVIOUS_POOL
from scripts.generalist_calculator_data import school
from scripts.generalist_material import DATA, EXT, OUT, ROOT, fingerprint, lines

POOL = DATA / "trajectory.jsonl"
SOURCE = EXT / "gsm-train.jsonl"
DEST = OUT / "school-programs/training.json"
NUMBER = re.compile(r"(?<![\w.])(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?!\w)")
WORDS = {
    word: i
    for i, word in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
        ]
    )
}
WORDS.update({"twice": 2, "double": 2, "half": 2, "triple": 3, "dozen": 12})


def public_values(question):
    spans = defaultdict(list)
    for value in NUMBER.finditer(question):
        token = value.group().rstrip(",")
        spans[Fraction(token.replace(",", ""))].append(
            [value.start(), value.start() + len(token)]
        )
    for word in re.finditer(r"\b[a-z]+\b", question.lower()):
        if word.group() in WORDS:
            spans[Fraction(WORDS[word.group()])].append([word.start(), word.end()])
    return spans


def linked(question, solution):
    work, final = solution.rsplit("####", 1)
    eqs = [eq.replace(",", "") for eq in re.findall(r"<<([^<>]+)>>", work)]
    published = execute(eqs, check_equalities=True)
    final = Fraction(final.strip().replace(",", ""))
    if published[-1] != final:
        raise ValueError("publisher final differs")
    public = public_values(question)
    prior = defaultdict(list)
    steps, edges, provenance = [], [], []
    for ix, (eq, expected) in enumerate(zip(eqs, published, strict=True)):
        expr = eq.split("=")[0].strip()
        if amount(expr) != expected:
            raise ValueError("independent arithmetic differs")
        patches = []
        inputs = set()
        literals = []
        for node in ast.walk(ast.parse(expr, mode="eval")):
            if not isinstance(node, ast.Constant):
                continue
            literal = ast.get_source_segment(expr, node)
            value = Fraction(literal)
            if prior[value] and value in public:
                raise ValueError("ambiguous prior result and public value")
            if len(prior[value]) > 1:
                raise ValueError("multiple prior results of equal value")
            if prior[value]:
                prev = prior[value][0]
                patches.append((node.col_offset, node.end_col_offset, f"r{prev + 1}"))
                inputs.add(prev)
            elif value in public:
                literals.append({"literal": literal, "spans": public[value]})
            else:
                raise ValueError("unattributed literal")
        for start, end, replacement in sorted(patches, reverse=True):
            expr = expr[:start] + replacement + expr[end:]
        steps.append(expr)
        edges.append(inputs)
        provenance.append(literals)
        prior[expected].append(ix)
    needed = {len(steps) - 1}
    for ix in reversed(range(len(steps))):
        if ix in needed:
            needed.update(edges[ix])
    if len(needed) != len(steps):
        raise ValueError("unused step")
    actual = execute(steps)
    if actual != published:
        raise ValueError("linked calculator disagrees")
    for ix, s in enumerate(steps):
        expanded = re.sub(
            r"\br([1-9]\d*)\b", lambda m: "(" + str(published[int(m[1]) - 1]) + ")", s
        )
        if amount(expanded) != actual[ix]:
            raise ValueError("independent replay differs")
    if len(steps) < 2:
        raise ValueError("single step")
    return {
        "steps": steps,
        "exact_values": [str(v) for v in actual],
        "public_operands": provenance,
    }


def prior_calculator_sources():
    # The calculator hashes original UTF-8 bytes. Other enrollments normalize
    # whitespace and case. Join through the actual publisher text first.
    canonical = {
        hashlib.sha256(r["question"].encode()).hexdigest(): fingerprint(r["question"])
        for r in lines(SOURCE)
    }
    return {
        canonical[r["id"].removeprefix("gsm-")]
        for r in lines(PREVIOUS_POOL)
        if r["family"] == "school-program"
    }


def build():
    pin = read(ROOT / "trajectory-data.json")
    if (
        digest(POOL) != pin["sha256"]
        or digest(SOURCE) != pin["source_files"][str(SOURCE)]
    ):
        raise ValueError("Changed publisher inputs")
    enrolled = {
        r["source_id"] for r in lines(POOL) if r["family"] == "worked-arithmetic"
    }
    if len(enrolled) != 512:
        raise ValueError("Expected the original 512 screened training sources")
    rows = {}
    if digest(PREVIOUS_POOL) != read(PREVIOUS_PIN)["training"]:
        raise ValueError("Historical calculator corpus differs")
    previous = prior_calculator_sources()
    if len(previous) != 512:
        raise ValueError("Expected all prior school programs")
    prior_status = Counter()
    rejections = {}
    reasons = Counter()
    seen = set()
    for r in lines(SOURCE):
        key = fingerprint(r["question"])
        if key not in enrolled:
            continue
        if key in seen:
            raise ValueError("Repeated source")
        seen.add(key)
        try:
            record = linked(r["question"], r["answer"])
        except (ValueError, ArithmeticError) as exc:
            reasons[str(exc)] += 1
            rejections[key] = str(exc)
            continue
        if key in previous:
            raise ValueError("Historical program training source repeated")
        try:
            old = school(r)
        except (ArithmeticError, ValueError, SyntaxError):
            prior_status["outside_previous_builder"] += 1
        else:
            if old["steps"] != record["steps"]:
                raise ValueError("Reference compilers disagree")
            prior_status["agrees_with_previous_builder"] += 1
        rows[key] = record
    if seen != enrolled:
        raise ValueError("Missing training sources")
    save(
        DEST,
        {
            "enrollment": digest(ROOT / "trajectory-data.json"),
            "source": digest(SOURCE),
            "accepted": rows,
            "rejected": reasons,
            "rejections_by_source": rejections,
            "historical_calculator_pool": digest(PREVIOUS_POOL),
            "historical_program_overlap": len(rows.keys() & previous),
            "reference_compiler": prior_status,
            "scope": "Training-only public source IDs index the enrolled publisher questions. Offsets identify printed numbers or explicit number words. They certify numerical support, not a unique semantic role. Every published equality, linked intermediate, dependency and final result was checked. No model outputs or evaluation examples enter this material.",
        },
    )
    print(len(rows), dict(reasons))


def remaining():
    """Recover only training questions absent from the four historical supervised pools."""
    pools = {
        DATA / "training.jsonl": "worked-math",
        DATA / "distill.jsonl": "checked-math",
        POOL: "worked-arithmetic",
        PREVIOUS_POOL: "school-program",
    }
    if digest(SOURCE) != read(DEST)["source"]:
        raise ValueError("Publisher training file differs")
    previous = prior_calculator_sources()
    for path, family in pools.items():
        if path != PREVIOUS_POOL:
            previous.update(
                r["source_id"] for r in lines(path) if r["family"] == family
            )
    seen, accepted, rejected = set(), {}, Counter()
    for row in lines(SOURCE):
        k = fingerprint(row["question"])
        if k in seen:
            raise ValueError("Publisher question fingerprint repeated")
        seen.add(k)
        if k in previous:
            continue
        try:
            accepted[k] = linked(row["question"], row["answer"])
        except (ValueError, ArithmeticError, SyntaxError) as e:
            rejected[str(e)] += 1
    if (
        previous - seen
        or accepted.keys() & previous
        or len(seen) != len(previous) + sum(rejected.values()) + len(accepted)
    ):
        raise ValueError("Source partition differs")
    cache = DATA / "remaining-linked-school.json"
    save(cache, accepted)
    save(
        OUT / "school-programs/remaining.json",
        {
            "publisher": digest(SOURCE),
            "pools": {str(p): digest(p) for p in pools},
            "excluded_prior_sources": len(previous),
            "publisher_questions": len(seen),
            "accepted": len(accepted),
            "rejected": rejected,
            "connected_steps": Counter(len(v["steps"]) for v in accepted.values()),
            "records_sha256": digest(cache),
            "scope": "Uses only official training questions. Excludes every source in the original worked-math, checked-math, worked-arithmetic and calculator school-program pools. Each accepted program was executed, independently checked, and linked to printed source operands. The generated detailed rows live beside the publisher inputs.",
        },
    )
    print(len(accepted), "additional certified training sources", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--remaining", action="store_true")
    remaining() if cli.parse_args().remaining else build()
