"""Freeze broad development, confirmation and external-transfer prompts by source group."""

import json
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
from mlx_lm.tokenizer_utils import load
from loopqwen.generate_cli import render
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_material import DATA, EXT, ROOT, lines, rows, fingerprint


def grams(tokens, stride):
    # Hash the natural content only. A 39-token shared span contains an indexed 32-token block.
    return {
        hashlib.blake2b(bytes_from(tokens[i : i + 32]), digest_size=12).digest()
        for i in range(0, len(tokens) - 31, stride)
    }


def bytes_from(ids):
    from array import array

    return array("I", ids).tobytes()


def freeze():
    tok = load(local_snapshot())
    prior = list(lines(DATA / "training.jsonl"))
    known = {r["prompt_hash"] for r in prior}
    overlap = set()
    for r in prior:
        overlap.update(grams(r["p"], 8))
    source_files = {}

    def source(p):
        source_files[str(p)] = digest(p)
        return p

    sections = defaultdict(list)

    def add(family, key, group, request, gold, grader, cap):
        sections[family].append(
            dict(
                family=family,
                key=str(key),
                group=str(group),
                prompt=request,
                gold=gold,
                grader=grader,
                cap=cap,
            )
        )

    for r in lines(source(EXT / "gsm-test-official.jsonl")):
        add(
            "grade-school-math",
            fingerprint(r["question"]),
            r["question"],
            r["question"],
            [r["answer"].rsplit("####", 1)[-1].strip()],
            "number",
            384,
        )
    for r in read(source(EXT / "coqa/coqa-dev-v1.0.json"))["data"]:
        a = r["answers"][0]["input_text"]
        alts = [x[0]["input_text"] for x in r.get("additional_answers", {}).values()]
        add(
            "story-comprehension",
            r["id"],
            r["id"],
            r["story"] + "\n\n" + r["questions"][0]["input_text"],
            [a, *alts],
            "span",
            192,
        )
    for ds in ("arc_challenge", "winogrande"):
        for i, r in enumerate(
            rows(source(Path("data/standard-five") / (ds + ".parquet")))
        ):
            if ds == "arc_challenge":
                opts = r["choices"]["text"]
                idx = r["choices"]["label"].index(r["answerKey"])
                q = r["question"]
            else:
                opts = [r["option1"], r["option2"]]
                idx = int(r["answer"]) - 1
                q = "Which expression belongs in the blank?\n" + r["sentence"]
            letters = "ABCDEFGH"
            query = (
                q
                + "\n"
                + "\n".join(f"{letters[n]}. {v}" for n, v in enumerate(opts))
                + "\nGive the letter of the best answer."
            )
            add(
                "science" if ds == "arc_challenge" else "commonsense",
                f"{ds}-{i}",
                fingerprint(q),
                query,
                [letters[idx], opts[idx]],
                "choice",
                192,
            )
    for r in lines(source(EXT / "folio/folio-validation.jsonl")):
        premise = "\n".join(r["premises"])
        add(
            "deduction",
            fingerprint(premise + r["conclusion"]),
            fingerprint(premise),
            premise
            + "\n\nClaim: "
            + r["conclusion"]
            + "\nGiven only the premises, is the claim true, false, or uncertain?",
            [r["label"]],
            "label",
            256,
        )
    for split in ("dev", "test"):
        for r in read(source(EXT / f"finqa/{split}.json")):
            text = "\n".join(
                [
                    *r["pre_text"],
                    *(" | ".join(map(str, t)) for t in r["table"]),
                    *r["post_text"],
                ]
            )
            target = str(r["qa"]["answer"]).strip()
            if not re.fullmatch(r"[-+$()\d.,% ]+", target) or not re.search(
                r"\d", target
            ):
                continue
            add(
                "financial-reports",
                r["id"],
                str(Path(r["filename"]).parent),
                text + "\n\n" + r["qa"]["question"],
                [target],
                "number",
                384,
            )
    for r in lines(source(Path("data/loopqwen-v2/sealed/ifeval-input.jsonl"))):
        add("instruction-following", r["key"], r["key"], r["prompt"], r, "ifeval", 768)
    for r in read(source(EXT / "svamp.json")):
        add(
            "svamp-transfer",
            r["ID"],
            r["Body"],
            r["Body"] + " " + r["Question"],
            [str(r["Answer"])],
            "number",
            384,
        )
    with ZipFile(source(EXT / "drop_dataset.zip")) as z:
        drop = json.loads(z.read("drop_dataset/drop_dataset_dev.json"))
        for k, passage in drop.items():
            for r in passage["qa_pairs"]:
                a = r["answer"]
                if a["number"]:
                    add(
                        "drop-transfer",
                        r["query_id"],
                        k,
                        passage["passage"] + "\n\n" + r["question"],
                        [a["number"]],
                        "number",
                        384,
                    )
                    break
    enrolled = defaultdict(list)
    rejected = Counter()
    groups = set()
    requests = set()
    for family, candidates in sorted(sections.items()):
        candidates.sort(key=lambda x: fingerprint("g1/46311/" + x["key"]))
        transfer = family.endswith("-transfer")
        counts = Counter()
        for r in candidates:
            split = (
                "transfer"
                if transfer
                else ("development" if counts["development"] < 32 else "confirmation")
            )
            group = (family, r["group"])
            q = fingerprint(r["prompt"])
            if group in groups or q in known or q in requests:
                continue
            text, _ = render(tok, r["prompt"], True)
            ids = tok.encode(text)
            if len(ids) > 1536 or grams(ids, 1) & overlap:
                rejected[family] += 1
                continue
            r["id"] = family + "/" + r["key"]
            r.update(prompt_ids=ids)
            enrolled[split].append(r)
            groups.add(group)
            requests.add(q)
            counts[split] += 1
            if counts[split] == 160:
                break
    pin = {}
    for name, subset in enrolled.items():
        subset.sort(key=lambda r: fingerprint("order/" + r["id"]))
        path = DATA / (name + ".json")
        save(path, subset)
        pin[name] = dict(
            sha256=digest(path),
            families=dict(Counter(r["family"] for r in subset)),
            ordered_ids=[r["id"] for r in subset],
        )
    save(
        ROOT / "panels.json",
        dict(
            splits=pin,
            excluded_long_or_overlapping=dict(rejected),
            source_sha256=source_files,
            training_sha=digest(DATA / "training.jsonl"),
        ),
    )
    print({k: v["families"] for k, v in pin.items()}, flush=True)


if __name__ == "__main__":
    freeze()
