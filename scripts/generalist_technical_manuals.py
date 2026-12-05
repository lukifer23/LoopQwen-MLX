"""Measure retention and executable delivery on two independent open GNU manual lineages."""

import argparse
import hashlib
import re
import time

import mlx.core as mx
from mlx import nn
from mlx_lm.tokenizer_utils import load

from loopqwen.calculator_tool import calculate
from loopqwen.episodic import project
from loopqwen.generalist_cli import prompt_ids, replies
from loopqwen.io import digest, read, save
from loopqwen.model_loader import local_snapshot
from scripts.generalist_calculator_results import correct
from scripts.generalist_evaluate import load_arm, serving_arm
from scripts.generalist_fit import BUDGET
from scripts.generalist_material import DATA, OUT, ROOT
from scripts.generalist_technical_rehearsal import (
    ARMS,
    BOOK,
    DATASET,
    FOLDER,
    LIMIT,
    path,
    spans,
)
from scripts.middle_depth_budget import worker
from scripts.middle_depth_manuals import evidence, material

DESIGN = ROOT / "technical-manual-transfer.md"
PIN = DESIGN.with_suffix(".json")
PUBLIC = DATA / "technical-manual-transfer.json"
DEST = FOLDER / "manuals"
READERS = ("base", BOOK, *ARMS.values())
PATTERNS = {
    "make": (
        r"(?m)^     objects = .+?\\\n +[^\n]+",
        r"jobserver unavailable: using -j\d+\.",
    ),
    "tar": (
        r"(?m)^ +-rw-r--r-- gray/staff +\d+ [^\n]* blues$",
        r"genfile --length \d+ > outfile",
    ),
}


def enroll():
    tok = load(local_snapshot())
    blocked = set()
    for p in (DATASET, path("mixed-48109")):
        for row in read(p):
            blocked.update(spans(row["compact"] + row["a"]))
    for row in read(DATA / "retention.json"):
        if "p" in row:
            blocked.update(spans(row["p"] + row["answers"][0]))
    passages, questions, sources = [], [], {}
    for name in ("make", "tar"):
        spec, original, _ = material(name)
        sources[name] = hashlib.sha256(original.encode()).hexdigest()
        headers = list(
            re.finditer(r"(?m)^File: [^\n]+?  Node: (.*?)(?:,  |\n)[^\n]*", original)
        )
        candidates = []
        for i, h in enumerate(headers):
            title = h[1]
            if any(s in title.lower() for s in ("license", "index", "copying", "top")):
                continue
            body = original[
                h.end() : headers[i + 1].start()
                if i + 1 < len(headers)
                else len(original)
            ]
            paragraphs = [x.strip() for x in body.split("\n\n") if len(x.split()) >= 24]
            if not paragraphs:
                continue
            # Retain the publisher's contiguous text from the first prose paragraph.
            start = body.index(paragraphs[0])
            ids = tok.encode(body[start : start + 2400], add_special_tokens=False)[:160]
            if len(ids) == 160 and not blocked.intersection(spans(ids)):
                candidates.append(
                    {"source": name, "node": title, "p": ids[:96], "a": ids[96:]}
                )
        selected = sorted(
            candidates,
            key=lambda r: hashlib.sha256((name + "/" + r["node"]).encode()).hexdigest(),
        )[:16]
        if len({r["node"] for r in selected}) != 16:
            raise ValueError(name)
        passages.extend(selected)
        for edition in ("original", "edited", "irrelevant"):
            doc = original
            for before, after in spec.get(edition, []):
                if doc.count(before) != 1:
                    raise ValueError(edition)
                doc = doc.replace(before, after)
            truth = evidence(name, doc)
            if name == "make":
                n, j = truth["objects"], truth["jobs"]
                target = truth["total_slots"]
                if n % j:
                    raise ValueError("The enrolled job counts must divide evenly")
                expr = f"{n} / {j} + 1"
            else:
                n, j = truth["blues_bytes"], truth["outfile_bytes"]
                target = truth["difference_bytes"]
                expr = f"{max(n, j)} - {min(n, j)}"
            returned = calculate([expr])["value"]
            if int(returned) != target:
                raise ValueError("Reference and calculator disagree")
            context = "\n".join(
                re.search(pattern, doc).group() for pattern in PATTERNS[name]
            )
            for condition in ("passages", "verified", "wrong"):
                question = (
                    spec["question"].split(" Explain using", 1)[0]
                    if name == "make"
                    else spec["question"].split(" Which file is larger", 1)[0]
                    + " What is the absolute difference in bytes?"
                )
                prompt = context + "\n\n" + question
                if condition != "passages":
                    prompt += f"\nA calculator reports {target + int(condition == 'wrong')}. Check the result against the excerpts."
                prompt += "\nReturn only the final number."
                questions.append(
                    {
                        "id": f"{name}/{edition}/{condition}",
                        "prompt": prompt,
                        "prompt_ids": prompt_ids(tok, prompt, False),
                        "gold": target,
                        "operands": [n, j],
                        "verified_expression": expr,
                    }
                )
    save(PUBLIC, {"prose": passages, "questions": questions})
    save(
        PIN,
        {
            "design": digest(DESIGN),
            "public": digest(PUBLIC),
            "manuals": sources,
            "readers": READERS,
            "training_order_datasets": [digest(DATASET), digest(path("mixed-48109"))],
        },
    )


def run(arm):
    pin = read(PIN)
    if pin["design"] != digest(DESIGN) or pin["public"] != digest(PUBLIC):
        raise ValueError("Different manual diagnostic")
    rows = read(PUBLIC)
    weights, bits = serving_arm(arm)
    from loopqwen import REVISION

    ident = {
        "enrollment": digest(PIN),
        "release": digest(weights) if weights else REVISION,
    }
    target = DEST / (arm + ".json")
    current = (
        read(target)
        if target.exists()
        else {"identity": ident, "rows": [], "answers": []}
    )
    if current["identity"] != ident:
        raise ValueError("Different manual reader")
    if len(current["rows"]) == 32 and len(current["answers"]) == 18:
        return
    with worker(
        "eval",
        "manual-transfer-" + arm,
        root=OUT,
        budgets=BUDGET,
        group_budget=LIMIT,
        additional_budget=("technical-manual-transfer", 290),
    ) as guard:
        if len(current["rows"]) < 32:
            model, _, _, _, recurrent = load_arm(arm)
            for row in rows["prose"][len(current["rows"]) :]:
                guard()
                p, a = row["p"], row["a"]
                mx.synchronize()
                start = time.monotonic()
                x = mx.array([p + a[:-1]])
                h = model.hidden(x) if recurrent else model.model(x)
                head = model.text if recurrent else model
                logits = project(head, h[0, len(p) - 1 :]).astype(mx.float32)
                loss = float(nn.losses.cross_entropy(logits, mx.array(a)).mean())
                current["rows"].append(
                    {
                        "source": row["source"],
                        "node": row["node"],
                        "nll": loss,
                        "tokens": len(a),
                        "seconds": time.monotonic() - start,
                    }
                )
                save(target, current)
            del model, head, logits, h
            mx.clear_cache()
        args = argparse.Namespace(
            weights=weights, bits=bits or 16, max_tokens=192, calculator=True
        )
        pending = rows["questions"][len(current["answers"]) :]
        tokenizer = load(local_snapshot())
        if any(
            prompt_ids(tokenizer, q["prompt"], False) != q["prompt_ids"]
            for q in pending
        ):
            raise ValueError("Native prompt tokens differ")
        for q, reply in zip(
            pending,
            replies(args, [(q["id"], q["prompt"]) for q in pending]),
            strict=True,
        ):
            if (reply["id"], reply["release"], reply["prompt_tokens"]) != (
                q["id"],
                ident["release"],
                len(q["prompt_ids"]),
            ):
                raise ValueError("Wrong reader or question")
            current["answers"].append(
                {
                    "id": q["id"],
                    "gold": q["gold"],
                    "correct": bool(
                        reply["finished"] and correct(reply["answer"], q["gold"], False)
                    ),
                    "reply": reply,
                }
            )
            save(target, current)
            guard()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("enroll", *READERS))
    arg = parser.parse_args().phase
    enroll() if arg == "enroll" else run(arg)
