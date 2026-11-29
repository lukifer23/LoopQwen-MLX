"""Audit counterfactual wording and numerical shortcuts in the two fitted streams."""

import re
from collections import Counter, defaultdict
from pathlib import Path

from loopqwen.evaluation.mechanism import unpack
from loopqwen.io import digest, read, save
from loopqwen.research.cross_view_study import tokenizer
from scripts.loopqwen_v2_common import MODELS, REPORT


def audit(folder, tok):
    rows = unpack(folder / "rows.json.gz")
    order = read(folder / "order.json")
    sources = defaultdict(dict)
    for i in set(order):
        r = rows[i]
        if r["bucket"] == "evidence":
            sources[r["source"]][r["skill"].removeprefix("scope-")] = r
    counts = Counter()
    margins = Counter()
    for source, variants in sources.items():
        edit = variants.get("material", variants.get("edit"))
        if not edit or "original" not in variants:
            continue
        orig = variants["original"]
        fixed = variants["irrelevant"]
        mask = lambda row: re.sub(r"\d+(?:\.\d+)?", "#", tok.decode(row["p"]))
        final = lambda row: tok.decode(row["y"]).split("</think>")[-1].strip()
        counts["paired_sources"] += 1
        counts["same_wording_mask_numbers"] += mask(orig) == mask(edit)
        counts["different_visible_targets"] += final(orig) != final(edit)
        counts["same_visible_target_irrelevant_edit"] += final(orig) == final(fixed)
        if source.startswith("regional/"):
            match = re.search(r"reported (\d+) more", final(edit))
            if match:
                margins[match[1]] += 1
    return dict(
        rows_sha256=digest(folder / "rows.json.gz"),
        order_sha256=digest(folder / "order.json"),
        counts=counts,
        regional_material_edit_margins=margins,
    )


if __name__ == "__main__":
    tok = tokenizer({"checkpoint": str(MODELS / "base")})
    result = {
        name: audit(Path("research/sources") / name, tok)
        for name in ("loopqwen-v2", "loopqwen-v2-correction")
    }
    save(REPORT / "wording-audit.json", result)
