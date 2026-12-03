"""Freeze a source-disjoint sensitivity set using identities only, before confirmation."""

import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from loopqwen.io import digest, read, save
from scripts.generalist_material import DATA, EXT, OUT, ROOT, fingerprint, lines


def audit():
    pins = {}
    exposure = defaultdict(set)

    def input_file(p):
        p = Path(p)
        pins[str(p)] = digest(p)
        return p

    def archive(name):
        p = input_file(Path("research/sources") / (name + ".json.gz"))
        return json.loads(gzip.decompress(p.read_bytes()))

    books = {}
    for split in ("train", "dev"):
        for r in read(input_file(EXT / "coqa" / ("coqa-" + split + "-v1.0.json")))[
            "data"
        ]:
            file = r["filename"]
            if r["source"] == "gutenberg":
                file = file.split(".txt/", 1)[0]
            books[r["id"]] = "coqa/" + r["source"] + "/" + file

    def lineage(r):
        if r["family"] == "story-comprehension":
            return books[r["key"]]
        if r["family"] == "financial-reports":
            return "report/" + r["group"]
        return r["id"]

    ret = input_file(DATA / "retention.json")
    for q in read(ret):
        ds, _, idx = q["id"].partition("/")
        family = {"arc_challenge": "science", "winogrande": "commonsense"}.get(ds)
        if family:
            exposure[f"{family}/{ds}-{idx}"].add("prior closed-book panel")

    prior = input_file("research/diagnostics/procedure/transfer-panel.json")
    for q in read(prior):
        if q["family"] == "gsm8k-thinking":
            stem = q["prompt"].removesuffix(
                " End with only the numerical answer on its own line."
            )
            exposure["grade-school-math/" + fingerprint(stem)].add(
                "earlier procedure transfer"
            )

    for name in ("training", "distill", "trajectory"):
        for r in lines(input_file(DATA / (name + ".jsonl"))):
            source = str(r["source_id"])
            if source in books:
                exposure[books[source]].add("generalist training pool")

    def report_lineage(s, source):
        match = re.search(r"(?:^|/)([A-Za-z0-9.-]+/\d{4})/page_", s)
        if match:
            exposure["report/" + match[1]].add(source)

    for name in (
        "shared-query/held",
        "shared-query/training",
        "shared-query/transfer-panel",
        "conversational-finance/training",
        "source-copy/conversation-panel",
    ):
        rows = archive(name)
        if isinstance(rows, dict):
            rows = rows["rows"]
        for r in rows:
            for key in ("id", "file", "source"):
                value = (
                    str(r.get(key, "")).removeprefix("Single_").removeprefix("Double_")
                )
                report_lineage(value, name)
            if r["id"] in books:
                exposure[books[r["id"]]].add(name)

    manifest = read(input_file(ROOT / "panels.json"))
    details = {}
    for split in ("development", "confirmation", "transfer"):
        p = input_file(DATA / (split + ".json"))
        if pins[str(p)] != manifest["splits"][split]["sha256"]:
            raise ValueError("Frozen cohort differs")
        cohort = read(p)
        if [r["id"] for r in cohort] != manifest["splits"][split]["ordered_ids"]:
            raise ValueError("Enrollment order differs")
        retained = []
        excluded = []
        counts = Counter()
        seen = set()
        for r in cohort:
            key = lineage(r)
            reasons = sorted(exposure.get(key, set()))
            if key in seen:
                reasons.append("same lineage earlier in this frozen split")
            seen.add(key)
            if reasons:
                excluded.append({"id": r["id"], "lineage": key, "reasons": reasons})
            else:
                retained.append(r["id"])
                counts[r["family"]] += 1
        details[split] = {
            "enrolled": len(cohort),
            "retained_ids": retained,
            "retained_by_family": counts,
            "excluded": excluded,
        }
        for key in seen:
            exposure[key].add("earlier generalist " + split)
    save(
        OUT / "source-exposure.json",
        {
            "method": digest(Path(__file__)),
            "inputs": pins,
            "splits": details,
            "scope": "Supplemental sensitivity using exact source identities in the enumerated public records. Includes candidate training pools as a conservative exclusion. CoQA Gutenberg chapters are grouped by book, other CoQA passages by source and filename, and FinQA pages by issuer and year. Retain the first eligible member of a repeated lineage in the original frozen order. No held-out correctness or model generation enters enrollment. Underlying web pretraining, paraphrases, unmapped historical experiments and cross-dataset reprints remain possible. All registered full panels stay available and are reported separately.",
        },
    )
    print(
        {
            s: (v["enrolled"], len(v["retained_ids"]), dict(v["retained_by_family"]))
            for s, v in details.items()
        }
    )


if __name__ == "__main__":
    audit()
