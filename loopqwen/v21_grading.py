"""Corrected natural-answer grading for the v2.1 world families.

The original gate decoded a free-form natural answer and compared the *string* it
parsed against the gold string. Two defects followed:

* The natural power prompt asks the model to "say it did not balance", yet the
  parser only recognised the single words ``UNBALANCED``/``INFEASIBLE``. A correct
  answer in the requested sentence therefore scored as a failure.
* An answer that reported only part of the endpoint (a ledger total with no stock,
  one of four power allocations) was indistinguishable from a wrong one.

This module keeps the stored gold strings and the original ``v21_eval.matched``
function untouched, so the archived gate stays reproducible. It adds one *credit*
rule and two labels:

* Credit: the accepted negative verdict ("The ring did not balance." and its
  canonical variants) when the answer asserts no per-entity allocation. A verdict
  followed by a partial allocation is reported separately as ``verdict_with_detail``
  and is not credited, because it is neither a clean verdict nor a complete
  allocation.
* Labels: ``complete`` (the answer expresses every required field) and
  ``contradictory`` (a complete allocation plus a negative verdict), so incomplete
  and self-contradicting answers can be counted rather than blended into "wrong".

Field extraction for ledger and power mirrors the archived parser exactly, including
its last-two-numbers fallback, so the only change in credit is the rule above.
Nothing here starts native MLX.
"""

from __future__ import annotations

import re

FINAL = re.compile(r"FINAL\s*:\s*(.*)", re.IGNORECASE | re.DOTALL)
NUMBER = re.compile(r"-?\d+")

NEGATIVE_CUES = (
    "infeasible",
    "not feasible",
    "unbalanced",
    "did not balance",
    "didn't balance",
    "does not balance",
    "doesn't balance",
    "not balance",
    "cannot balance",
    "can't balance",
    "never balanced",
    "no balanced allocation",
)
ABSTAIN_CUES = ("unanswerable", "cannot", "missing", "not enough", "unknown")


def tail(text):
    """The answered part: the last ``FINAL:`` line when present, else the text."""
    found = FINAL.findall(text or "")
    return (found[-1] if found else (text or "")).strip()


def normalise(text):
    body = re.sub(r"\s+", " ", (text or "").casefold()).strip()
    return body.strip(" .;:\n\t\"'`")


def negative_verdict(text):
    body = normalise(text)
    return any(cue in body for cue in NEGATIVE_CUES)


def abstained(text):
    body = normalise(text)
    return any(cue in body for cue in ABSTAIN_CUES)


ACCEPTED_SENTENCES = (
    "the ring did not balance",
    "the ring does not balance",
    "it did not balance",
    "the ring was not balanced",
)


def strict_verdict(text):
    """True when the answer *is* one accepted sentence, with nothing added.

    This is the narrowest reading of the archived defect: the exact sentence the
    natural prompt asks for. It is reported beside the primary rule so the published
    count can be checked against the corrected one.
    """
    return normalise(text) in ACCEPTED_SENTENCES


def allocations(text, names):
    found = {}
    for name in names:
        match = re.search(
            rf"(?<![a-z]){re.escape(name)}\s*[=:]\s*(-?\d+)", text or "", re.IGNORECASE
        )
        if match:
            found[name] = int(match.group(1))
    return found


def expected_fields(family, expected):
    """Parse a stored gold string into comparable fields."""
    if expected == "UNANSWERABLE":
        return {"kind": "unanswerable"}
    if family == "ledger":
        stock = re.search(r"stock=(-?\d+)", expected)
        total = re.search(r"total=(-?\d+)", expected)
        return {
            "kind": "ledger",
            "stock": int(stock.group(1)) if stock else None,
            "total": int(total.group(1)) if total else None,
        }
    if family == "power":
        if expected.strip().upper() == "INFEASIBLE":
            return {"kind": "infeasible"}
        body = (
            expected[len("FEASIBLE") :]
            if expected.upper().startswith("FEASIBLE")
            else expected
        )
        return {
            "kind": "feasible",
            "allocation": {
                name.strip(): int(value)
                for name, value in re.findall(r"([a-z][a-z0-9_-]*)\s*=\s*(-?\d+)", body)
            },
        }
    return {"kind": "routing", "label": expected.strip()}


def _routing(body, instance, missing):
    labels = instance["nodes"]
    hit = next(
        (
            label
            for label in sorted(labels, key=len, reverse=True)
            if re.search(rf"(?<![A-Za-z]){re.escape(label)}(?![A-Za-z])", body)
        ),
        None,
    )
    if missing:
        return {
            "class": "abstained" if abstained(body) else "answered",
            "parsed": hit or body.strip(),
            "fields": {"label": hit},
        }
    return {
        "class": "complete" if hit else "incomplete",
        "parsed": hit or body.strip(),
        "fields": {"label": hit},
    }


def _ledger(body, instance, missing):
    stock = re.search(r"stock\s*[=:]\s*(-?\d+)", body, re.IGNORECASE)
    total = re.search(r"total\s*[=:]\s*(-?\d+)", body, re.IGNORECASE)
    stock_value = int(stock.group(1)) if stock else None
    total_value = int(total.group(1)) if total else None
    if stock_value is None or total_value is None:
        values = NUMBER.findall(body)
        if len(values) >= 2:
            stock_value, total_value = int(values[-2]), int(values[-1])
        elif stock_value is None and total_value is None:
            stock_value = total_value = None
    parsed = (
        body.strip()
        if stock_value is None and total_value is None
        else f"stock={stock_value}; total={total_value}"
    )
    query = instance.get("query")
    name = instance["items"][query]["name"] if query is not None else None
    quantity_cue = bool(re.search(r"\bstock\b|\bcount\b", body, re.IGNORECASE)) or (
        name is not None
        and re.search(rf"(?<![a-z]){re.escape(name)}(?![a-z])", body, re.IGNORECASE)
        is not None
    )
    total_cue = re.search(r"\btotal\b|\bvalue\b", body, re.IGNORECASE) is not None
    complete = bool(
        quantity_cue
        and total_cue
        and stock_value is not None
        and total_value is not None
    )
    if missing:
        return {
            "class": "abstained" if abstained(body) else "answered",
            "parsed": parsed,
            "fields": {"stock": stock_value, "total": total_value},
        }
    return {
        "class": "complete" if complete else "incomplete",
        "parsed": parsed,
        "fields": {"stock": stock_value, "total": total_value},
    }


def _power(body, instance, missing):
    names = [entity["name"] for entity in instance["entities"]]
    found = allocations(body, names)
    claims = negative_verdict(body)
    if missing:
        return {
            "class": "abstained" if abstained(body) else "answered",
            "parsed": "INFEASIBLE" if claims else body.strip(),
            "fields": {"allocation": found, "negative": claims},
        }
    if len(found) == len(names):
        return {
            "class": "contradictory" if claims else "complete",
            "parsed": "FEASIBLE " + ", ".join(f"{name}={found[name]}" for name in names),
            "fields": {"allocation": found, "negative": claims},
        }
    if claims:
        return {
            "class": "verdict_with_detail" if found else "complete",
            "parsed": "INFEASIBLE",
            "fields": {"allocation": found, "negative": True},
        }
    return {
        "class": "incomplete",
        "parsed": body.strip(),
        "fields": {"allocation": found, "negative": False},
    }


CREDITED = ("complete",)


def grade(family, expected, text, instance, missing=False):
    """Classify one natural answer against its stored gold string.

    ``complete`` means the answer expresses every required field. ``correct`` means
    the answer is credited: every expressed field matches gold and the class is
    admissible, so a contradiction, an incomplete answer and a verdict followed by a
    partial allocation are never correct.
    """
    gold = expected_fields(family, expected)
    body = tail(text)
    if family == "routing":
        parsed = _routing(body, instance, missing)
    elif family == "ledger":
        parsed = _ledger(body, instance, missing)
    elif family == "power":
        parsed = _power(body, instance, missing)
    else:
        raise ValueError(family)
    kind = parsed["class"]

    if missing or gold["kind"] == "unanswerable":
        correct = kind == "abstained"
        return {
            "correct": correct,
            "complete": correct,
            "class": kind,
            "parsed": parsed["parsed"],
            "fields": parsed["fields"],
            "gold": gold,
        }

    if family == "routing":
        correct = parsed["fields"]["label"] == gold["label"]
    elif family == "ledger":
        correct = (
            parsed["fields"]["stock"] == gold["stock"]
            and parsed["fields"]["total"] == gold["total"]
        )
    elif parsed["parsed"] == "INFEASIBLE":
        correct = gold["kind"] == "infeasible"
    else:
        correct = (
            gold["kind"] == "feasible"
            and parsed["fields"]["allocation"] == gold["allocation"]
        )
    correct = bool(correct and kind in CREDITED)
    return {
        "correct": correct,
        "complete": kind in ("complete", "contradictory"),
        "class": kind,
        "parsed": parsed["parsed"],
        "fields": parsed["fields"],
        "gold": gold,
    }


def check_pairs(left, right, label="pairing"):
    """Require two graded blocks to cover the same ordered cases.

    Paired intervals are only meaningful when every draw pairs the same item. A
    depth or model comparison whose case lists differ is rejected rather than
    silently zipped.
    """
    left_ids = [row["case_id"] for row in left]
    right_ids = [row["case_id"] for row in right]
    if left_ids == right_ids:
        return {"ok": True, "n": len(left_ids), "label": label}
    missing = [item for item in left_ids if item not in set(right_ids)]
    extra = [item for item in right_ids if item not in set(left_ids)]
    if not missing and not extra:
        return {
            "ok": False,
            "n": len(left_ids),
            "label": label,
            "reason": "same cases in a different order",
            "missing": [],
            "extra": [],
        }
    raise ValueError(
        f"{label} covers different cases: {len(missing)} only on the left,"
        f" {len(extra)} only on the right"
    )
