"""Construct the common six-family stream from existing training material and new executable worlds."""

import json
import random
from pathlib import Path
from collections import defaultdict
from mlx_lm.utils import load_tokenizer
from loopqwen.data.procedure import world, FAMILIES
from loopqwen.io import read, save, digest
from loopqwen.procedure_cli import policy
from scripts.procedure_attempts import ROOT, OUT
from scripts.procedure_transfer import sql_world
from loopqwen.v3.features import BASE


def policy_case(split, i):
    rng = random.Random(f"policy/{split}/{i}")
    name, other = rng.sample(
        ["Ash", "Birch", "Vale", "Park", "Sable", "Grove", "Flint", "Iris"], 2
    )
    proceeds = rng.randrange(100, 250) * 100
    contribution = rng.randrange(10, 30) * 100
    recon = rng.randrange(5, 25) * 50
    fees = rng.randrange(2, 12) * 50
    transport = rng.randrange(2, 12) * 50
    cap = proceeds - contribution - recon - fees
    offer = cap - transport // 2
    editions = []
    for e in (0, 1):
        lines = []
        for j, s in enumerate((name, other)):
            operands = [
                ("expects", proceeds, "in proceeds"),
                ("requires", contribution, "for contribution"),
                ("deducts", recon, "for reconditioning"),
                ("deducts", fees, "for fees"),
            ]
            if s == name and e == (i % 2):
                operands.append(("deducts", transport, "for transport"))
            for n, (verb, v, why) in enumerate(operands):
                cents = (i + n) % 3 == 0
                amount, unit = (v * 100, "cents") if cents else (v, "dollars")
                lines.append(
                    f"[{s[0]}{j}{n}] Store {s} {verb} {amount:,} {unit} {why}."
                )
        random.Random(f"{i}/order").shuffle(lines)
        doc = (
            "Invented purchasing policy. Subtract all requirements and deductions from expected proceeds. Accept offers at or below the cap.\n"
            + "\n".join(lines)
        )
        answers = []
        for s in (name, other):
            question = f"Store {s}, offer {offer:,} dollars"
            answer = policy(doc, question)
            expected = cap - (transport if s == name and e == i % 2 else 0)
            if answer["cap_cents"] != expected * 100 or answer["action"] != (
                "accept" if offer <= expected else "decline"
            ):
                raise ValueError(doc)
            answers.append(dict(question=question, **answer))
        editions.append(dict(document=doc, answers=answers))
    return editions


def main():
    tok = load_tokenizer(BASE)
    gsm = Path("data/research_external/gsm-train.jsonl")
    prose = Path("research/data/source-balanced-training.json")
    corpus = read(prose)
    rng = random.Random(62720)
    books = [r for r in corpus["rows"] if r["source"].startswith("PG19/train/")]
    rng.shuffle(books)
    seen = set()
    distinct = []
    for r in books:
        if r["source"] not in seen:
            distinct.append(r)
            seen.add(r["source"])
    used = {r["id"] for r in distinct}
    distinct.extend(r for r in books if r["id"] not in used)
    problems = list(map(json.loads, gsm.read_text().splitlines()))
    rng.shuffle(problems)
    rows = []
    for i in range(80):
        w = world("conversion-training", i, FAMILIES[i % 6])
        e, q = rng.randrange(2), rng.randrange(2)
        choices = [
            (
                "dials",
                w["id"],
                w["documents"][e] + w["questions"][q],
                " " + w["answers"][e][q] + "\n",
            )
        ]
        p = policy_case("train", i)[e]
        a = p["answers"][q]
        choices.append(
            (
                "policy",
                f"policy-{i}",
                p["document"] + "\n" + a["question"] + ". Decision?\nAnswer:",
                " " + a["action"] + "\n",
            )
        )
        sql = sql_world(800 + i)["rows"][rng.randrange(4)]
        choices.append(
            (
                "sqlite",
                f"sqlite-{i}",
                "\n".join(sql["commands"]) + "\nResult of the last query:",
                " " + str(sql["reference"]) + "\n",
            )
        )
        problem = problems[i]
        choices.append(
            (
                "gsm8k-train",
                problem["question"],
                problem["question"] + "\nFinal answer:",
                " " + problem["answer"].split("#### ")[-1].strip() + "\n",
            )
        )
        # A new publication with two joined identifiers, an independent reference and a distracting route.
        names = rng.sample(
            ["Ilex", "Birch", "Olive", "Gorse", "Cedar", "Fir", "Elm", "Larch"], 3
        )
        serial = [f"V{rng.randrange(1000000):06}" for _ in range(3)]
        aliases = rng.sample(
            ["quay", "west shed", "ridge", "south shed", "stair", "annex"], 3
        )
        facts = [f"The {s} team uses the {j}." for s, j in zip(names, aliases)]
        facts += [f"The dossier at the {j} is {n}." for j, n in zip(aliases, serial)]
        rng.shuffle(facts)
        choices.append(
            (
                "publication",
                f"publication-{i}",
                " ".join(facts)
                + f"\nWhich dossier serves the {names[q]} team?\nAnswer:",
                " " + serial[q] + "\n",
            )
        )
        for family, key, prompt, answer in choices:
            rows.append(
                dict(family=family, id=key, p=tok.encode(prompt), a=tok.encode(answer))
            )
        passage = distinct[i]
        rows.append(
            dict(
                family="ordinary-prose",
                id=passage["id"],
                p=passage["ids"][:64],
                a=passage["ids"][64:96],
                source=passage["source"],
            )
        )
    rng.shuffle(rows)
    path = ROOT / "conversion-training.json"
    save(path, rows)
    sizes = defaultdict(list)
    for row in rows:
        sizes[row["family"]].append([len(row["p"]), len(row["a"])])
    save(
        OUT / "mixture.json",
        dict(
            sha=digest(path),
            sources={str(x): digest(x) for x in (prose, gsm)},
            by_family={
                k: dict(
                    examples=len(v),
                    prompt_tokens=sum(x[0] for x in v),
                    target_tokens=sum(x[1] for x in v),
                    lengths=[sum(x) for x in v],
                )
                for k, v in sizes.items()
            },
        ),
    )


if __name__ == "__main__":
    main()
