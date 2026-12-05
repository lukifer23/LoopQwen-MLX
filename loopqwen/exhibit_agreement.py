"""Choose between a worked program and the native reader's source-grounded calculation."""

import time
from fractions import Fraction

from .calculation_evidence import program_shape, proposed
from .checked_equation import check
from .exhibit_alignment import ask
from .exhibit_retrieval import literal, table_query
from .generalist_calculator import decimal_answer

CONVENTIONAL = {Fraction(0), Fraction(1), Fraction(100)}


def amounts(raw_values):
    found = set()
    for raw in raw_values:
        try:
            found.add(Fraction(literal(raw)))
        except ValueError:
            continue
    return found - CONVENTIONAL


def native_program(reply, delivery):
    if reply["capped"]:
        return None
    if delivery["status"] == "executed":
        steps = delivery["steps"]
        value = delivery["answer"]
    else:
        eq = proposed(reply["text"], reply["visible"])
        if eq is None or eq["inferred_ratio_percent"]:
            return None
        steps = [eq["expression"].replace(",", "")]
        value = decimal_answer(Fraction(eq["exact"]))
    operands, _ = program_shape(steps)
    return {
        "steps": steps,
        "amounts": sorted(set(map(Fraction, operands)) - CONVENTIONAL),
        "value": value,
    }


def decide(db, prompt, generated, delivery):
    start = time.perf_counter_ns()
    retrieved = ask(db, prompt)
    retrieval_ns = time.perf_counter_ns() - start
    start = time.perf_counter_ns()
    plan = native_program(generated, delivery)
    retrieved_values = amounts(x[2] for x in retrieved.get("evidence", {}).values())
    grounded = agreement = False
    if plan and retrieved["method"] != "named-cell":
        table, _ = table_query(prompt)
        visible_values = amounts(v for r in table[1:] for v in r[1:])
        operands = set(plan["amounts"])
        grounded = bool(operands) and operands <= visible_values
        agreement = grounded and operands == retrieved_values
    value, proof = check(generated["text"], not generated["capped"])
    native = delivery["answer"] if not generated["capped"] else ""
    choices = {
        "native": native,
        "checked": value if proof else native,
        "retrieved": retrieved["answer"],
        "grounded": plan["value"] if grounded else retrieved["answer"],
        "agreement": plan["value"] if agreement else retrieved["answer"],
    }
    if plan:
        plan["amounts"] = list(map(str, plan["amounts"]))
    decision_ns = time.perf_counter_ns() - start
    return {
        "choices": choices,
        "retrieval": retrieved,
        "native_plan": plan,
        "checked_proof": proof,
        "grounded": grounded,
        "agreement": agreement,
        "retrieval_ns": retrieval_ns,
        "decision_ns": decision_ns,
    }


def ordinary(db, prompt, generated):
    """Select a delivered answer using only the public request and native completion."""
    from .exhibit_retrieval import report_exhibit
    from .generalist_calculator import deliver

    finished = not generated["capped"]
    delivery = deliver(generated["visible"], finished=finished)
    exhibit = report_exhibit(prompt)
    if exhibit is not None:
        try:
            table_query(exhibit)
        except ValueError:
            exhibit = None
    if exhibit is not None:
        result = decide(db, exhibit, generated, delivery)
        if result["grounded"] or result["retrieval"]["method"] in {
            "executed",
            "named-cell",
        }:
            return (
                result["choices"]["grounded"],
                "native-grounded" if result["grounded"] else "retrieved",
                result,
            )
    if delivery["status"] != "ordinary":
        return delivery["answer"], delivery["status"], delivery
    answer, proof = check(generated["text"], finished)
    if proof:
        return answer, "checked", proof
    return generated["visible"], "ordinary", None


def read_revisions(
    store, revisions, question, index, weights, cap, *, calculation_cache=None
):
    """Read each source edition. Unique named cells finish before a native reader is loaded."""
    from argparse import Namespace
    from contextlib import closing
    from itertools import chain

    from . import REVISION, revision_calculation as cache
    from .exhibit_retrieval import open_index, public_lookup
    from .generalist_cli import replies
    from .io import digest
    from .procedure_cli import artifact

    if not question.strip() or cap < 1:
        raise ValueError(
            "Expected a nonempty exhibit question and positive answer allowance"
        )
    started = time.perf_counter()
    index_sha = digest(index)
    with closing(open_index(index)) as db:
        sources, design = db.execute(
            "SELECT sources,design FROM registration"
        ).fetchone()
        index_seconds = time.perf_counter() - started
        records = []
        outstanding = []
        for rev in revisions:
            begin = time.perf_counter()
            doc, size = artifact(store, rev)
            prompt = doc["text"].rstrip("\r\n") + "\n\n" + question
            named = public_lookup(prompt)
            row = {
                "revision": rev,
                "artifact_bytes": size,
                "source_open": True,
                "question": question,
                "index_sha256": index_sha,
                "index_bytes": index.stat().st_size,
                "training_sources": sources,
                "index_design": design,
                "index_load_seconds": index_seconds,
                "source_read_and_lookup_seconds": time.perf_counter() - begin,
            }
            index_seconds = 0.0
            if named is not None:
                row.update(
                    answer=named,
                    method="named-cell",
                    model_invoked=False,
                    status="answered",
                )
            else:
                outstanding.append((len(records), prompt, doc["parent"]))
            records.append(row)
        options = Namespace(
            weights=weights, bits=8 if weights else 16, max_tokens=cap, calculator=True
        )
        prompts = {}
        model = (
            (digest(weights) if weights else REVISION)
            if calculation_cache and outstanding
            else None
        )

        def pending():
            for i, prompt, parent in outstanding:
                row = records[i]
                begin = time.perf_counter()
                if calculation_cache and parent:
                    identity = cache.key(parent, question, model, index_sha, cap)
                    restored = cache.restore(calculation_cache, identity)
                    if restored:
                        steps, size = restored
                        original, parent_bytes = artifact(store, parent)
                        result = cache.rebind(
                            original["text"].rstrip("\r\n") + "\n\n" + question, prompt, steps
                        )
                        row.update(
                            parent_cache_bytes=size, parent_source_bytes=parent_bytes
                        )
                        if result:
                            current = {**identity, "revision": row["revision"]}
                            written = cache.store(
                                calculation_cache, current, result["steps"]
                            )
                            row.update(
                                answer=result["answer"],
                                method="revised-calculation",
                                model_invoked=False,
                                parent_revision=parent,
                                evidence=result,
                                status="answered",
                                cache_bytes=written,
                                cache_read_write_seconds=time.perf_counter() - begin,
                            )
                            continue
                if calculation_cache:
                    row["cache_read_seconds"] = time.perf_counter() - begin
                prompts[str(i)] = (i, prompt)
                yield str(i), prompt

        requests = pending()
        first = next(requests, None)
        if first is not None:
            for reply in replies(options, chain((first,), requests)):
                i, prompt = prompts.pop(reply["id"])
                generated = {
                    "text": reply["text"],
                    "visible": reply["assistant_answer"],
                    "capped": not reply["finished"],
                }
                decision = decide(db, prompt, generated, reply["calculator"])
                records[i].update(
                    answer=decision["choices"]["grounded"],
                    method="native-calculation"
                    if decision["grounded"]
                    else "worked-program",
                    status="answered"
                    if decision["choices"]["grounded"]
                    else "abstained",
                    model_invoked=True,
                    generation=reply,
                    evidence=decision,
                )
                if calculation_cache and decision["grounded"]:
                    begin = time.perf_counter()
                    identity = cache.key(
                        records[i]["revision"], question, model, index_sha, cap
                    )
                    records[i]["cache_bytes"] = cache.store(
                        calculation_cache, identity, decision["native_plan"]["steps"]
                    )
                    records[i]["cache_write_seconds"] = time.perf_counter() - begin
        if prompts or any("status" not in row for row in records):
            raise ValueError("Missing exhibit decision")
    return records
