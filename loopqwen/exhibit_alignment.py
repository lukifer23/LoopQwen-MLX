"""Select a worked program jointly with its binding to the supplied exhibit."""

import json

from .exhibit_retrieval import (
    YEARS,
    distinct_assignment,
    execute_bound,
    public_lookup,
    similarity,
    table_query,
    terms,
)


def heading_words(text, question):
    words = terms(text, question)
    if YEARS.search(text):
        words.add("calendar-year")
    return words


def match_axis(roles, headings, before, after):
    candidates = [heading_words(label, after) for label in headings]
    question = terms(after, after)
    source_question = terms(before, before)
    named = set.union(*candidates) & question
    scores = []
    for role in roles:
        label = heading_words(role["label"], before)
        old_reference = label & source_question
        values = []
        for j, target in enumerate(candidates):
            reference = target & question
            # A year, row name or other phrase explicitly used in the question
            # can bind even when its printed wording differs across exhibits.
            support = len(reference) / max(1, len(target))
            source_support = len(old_reference) / max(1, len(label))
            value = (
                2 * similarity(label, target)
                + similarity(old_reference, reference)
                + support
                + (1 - abs(source_support - support))
                + 0.25 * (1 - abs(role["position"] - j / max(1, len(candidates) - 1)))
            )
            values.append(value)
        scores.append(values)
    indices, value = distinct_assignment(scores)
    matched = set().union(*(candidates[i - 1] for i in indices))
    coverage = len(matched & named) / max(1, len(named))
    return indices, value / (5.25 * len(roles)) + coverage


def ask(db, prompt, *, limit=8, transpose=True):
    table, question = table_query(prompt)
    named = public_lookup(prompt)
    if named is not None:
        return {"method": "named-cell", "answer": named}
    words = terms(question, question)
    search = " OR ".join('"' + w + '"' for w in sorted(words))
    if limit not in (1, 8):
        raise ValueError("Unsupported number of worked examples")
    hits = (
        db.execute(
            "SELECT source,plan FROM examples WHERE examples MATCH ? "
            "ORDER BY bm25(examples),rowid LIMIT ?",
            (search, limit),
        ).fetchall()
        if search
        else []
    )
    axes = ([row[0] for row in table[1:]], table[0][1:])
    winner = None
    for rank, (source, raw) in enumerate(hits, 1):
        plan = json.loads(raw)
        previous = plan["question"]
        relevance = similarity(terms(previous, previous), words)
        for flipped in (False, True) if transpose else (False,):
            try:
                rows, row_score = match_axis(
                    plan["rows"], axes[int(flipped)], previous, question
                )
                cols, col_score = match_axis(
                    plan["cols"], axes[int(not flipped)], previous, question
                )
            except ValueError:
                continue
            score = 2 * relevance + (row_score + col_score) / 2 + 0.35 / rank
            if winner is not None and score <= winner["score"]:
                continue
            delivered = execute_bound(
                table, plan, source, rows, cols, transpose=flipped
            )
            if delivered["method"] == "executed":
                winner = {
                    **delivered,
                    "rank": rank,
                    "transposed": flipped,
                    "score": score,
                }
    return winner or {
        "method": "abstain",
        "answer": "",
        "reason": "No executable binding",
    }
