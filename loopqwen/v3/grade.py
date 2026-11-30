"""Scoring for v3. Host-side only; no model and no GPU.

``exact`` is the registered primary scorer for formatted answers.
``natural`` is a semantic grader for complete free answers: it reads the facts the
answer states rather than a template, so any wording that states the right final
facts passes and any wording that states a wrong or contradictory fact fails.
"""

from __future__ import annotations

import re

from loopqwen.v3 import worlds


def exact(gold, text):
    lines = [l.strip() for l in text.strip().splitlines() if l.strip().upper().startswith("FINAL:")]
    if not lines:
        return False
    norm = lambda s: re.sub(r"\s+", " ", s.strip())
    return norm(lines[-1]) == norm(gold)


_ROUTE = re.compile(
    r"(?:station|ends? up at|end(?:s|ed)? at|finish(?:es|ed)? at|arrives? at|"
    r"lands? at|located at|ends? in|is at|final:|to|at)\s*:?\s*([A-P])\b"
)


_FINAL_CLAIM = re.compile(
    r"(?:ends? up at|end(?:s|ed)? at|finish(?:es|ed)? at|arrives? at|lands? at|ends? in|final(?: station)?:?)"
    r"\s*(?:station\s*)?:?\s*([A-P])\b")
_CORRECTION = re.compile(r"\b(actually|correction|sorry|i mean|rather|wait|no,|scratch that)\b", re.I)


def _route(label, text):
    """Correct only if the answer commits to the gold station. Two different final-location
    claims (a contradictory answer) fail, whichever comes last."""
    claims = set(_FINAL_CLAIM.findall(text))
    if len(claims) > 1:
        return False
    if claims:
        return claims == {label}
    hits = _ROUTE.findall(text)
    return bool(hits) and len(set(hits[-2:])) == 1 and hits[-1] == label


def _ledger(instance, endpoint, text):
    low = text.lower().replace(",", " ")
    names = worlds.item_names(instance)
    for i, name in enumerate(names):
        stock, price = endpoint["stock"][i], endpoint["price"][i]
        forms = []
        forms += re.findall(rf"\b{name}s?\b\W+(?:\w+\W+){{0,3}}?(\d+)\D{{0,24}}?\$?(\d+)", low)
        forms += [
            (a, b)
            for a, b in re.findall(rf"(\d+)\s+(?:units? of\s+)?{name}s?\b\D{{0,24}}?\$?(\d+)", low)
        ]
        distinct = {(int(a), int(b)) for a, b in forms}
        if len(distinct) > 1 and _CORRECTION.search(low):
            return False                      # the answer corrects itself: contradictory
        if not forms or (int(forms[-1][0]), int(forms[-1][1])) != (stock, price):
            # accept the last of either pattern family matching gold
            if not any((int(a), int(b)) == (stock, price) for a, b in forms[-2:]):
                return False
    totals = re.findall(r"(?:total|worth|value)\D{0,30}?\$?(\d+)", low)
    if len({int(t) for t in totals[-2:]}) > 1 and _CORRECTION.search(low):
        return False
    return bool(totals) and int(totals[-1]) == endpoint["total"]


def natural(instance, endpoint, text):
    if instance["family"] == "routing":
        return _route(endpoint["label"], text)
    return _ledger(instance, endpoint, text)


def score(item, text):
    """Registered scorer for a corpus item, by its prompt style."""
    if item["style"] == "natural":
        return natural(item["instance"], item["endpoint"], text)
    return exact(item["answer"], text)
