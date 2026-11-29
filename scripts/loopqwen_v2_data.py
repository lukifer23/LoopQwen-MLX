"""Build and audit a token-balanced stream of whole groups and real tool histories."""

import csv
import io
import json
import random
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from loopqwen import qwen_tools
from loopqwen.calculator_tool import tool
from loopqwen.csv_tools import tools as csv_tools
from loopqwen.evaluation.mechanism import packed, unpack
from loopqwen.identity import fingerprint
from loopqwen.io import digest, save
from loopqwen.research.cross_view_study import tokenizer
from loopqwen.research.native_function_data import token_pair
from scripts.loopqwen_v2_common import MODELS, SEED
from scripts.program_language_material import answer, call, observed, user

DATA = Path("research/sources/loopqwen-v2")
PARENT_ROWS = Path("research/sources/middle-depth/training.json.gz")
MIX = dict(ordinary=0.4, evidence=0.35, tools=0.25)
SCENES = (
    (
        "pottery",
        "glaze jars",
        "supply room",
        "requested",
        "usable",
        "replacement price",
        "dollars",
    ),
    (
        "press",
        "proof sheets",
        "print shop",
        "ordered",
        "accepted",
        "reprint fee",
        "credits",
    ),
    (
        "festival",
        "stage lamps",
        "lighting desk",
        "promised",
        "tested",
        "rental charge",
        "dollars",
    ),
    (
        "orchard",
        "pear trays",
        "packing shed",
        "needed",
        "packed",
        "packing fee",
        "credits",
    ),
    (
        "ceramics",
        "tile boxes",
        "warehouse",
        "specified",
        "delivered",
        "replacement cost",
        "dollars",
    ),
)


def prepare():
    tok = tokenizer({"checkpoint": str(MODELS / "base")})
    units = defaultdict(list)
    rows = []
    inputs = {str(PARENT_ROWS): digest(PARENT_ROWS)}

    def unit(bucket, group, turns):
        indices = []
        for row in turns:
            if (
                row["y"][-1] != tok.convert_tokens_to_ids("<|im_end|>")
                or tok.decode(row["y"]).count("</think>") != 1
            ):
                raise ValueError("Unclosed or duplicated thinking segment")
            indices.append(len(rows))
            rows.append(dict(row, bucket=bucket, source=group))
        units[bucket].append(indices)

    def encode(i, messages, target, providers=(), foil=None, label=None):
        defs = qwen_tools.declarations(providers)

        def tokens(t):
            return token_pair(tok, dict(messages=messages, tools=defs, target=t))

        p, y = tokens(target)
        neg = []
        if foil is not None:
            _, other = tokens(foil)
            first = next(i for i, (a, b) in enumerate(zip(y, other)) if a != b)
            neg = [[first, other[first]]]
        return dict(id=i, p=p, y=y, negatives=neg, skill=label)

    for r in unpack(PARENT_ROWS):
        if r["family"] in ("reasoning", "chat") and len(r["y"]) <= 160:
            unit("ordinary", r["cluster"], [dict(r, skill=r["family"])])
    dolly = Path("data/research_external/dolly/original.jsonl")
    from scripts.program_language_material import DOLLY_SHA

    assert digest(dolly) == DOLLY_SHA
    inputs[str(dolly)] = DOLLY_SHA
    records = sorted(
        (json.loads(line) for line in dolly.read_text().splitlines()), key=fingerprint
    )
    for category in ("open_qa", "closed_qa", "information_extraction", "brainstorming"):
        n = 0
        for r in records:
            if (
                r["category"] != category
                or len(r["instruction"] + r["context"]) > 1700
                or len(r["response"]) > 460
            ):
                continue
            key = "dolly/" + fingerprint(r)
            row = encode(
                key,
                [user((r["instruction"] + "\n\n" + r["context"]).strip())],
                answer(r["response"]),
                label=category,
            )
            if len(row["y"]) <= 128:
                unit("ordinary", key, [row])
                n += 1
            if n == 45:
                break
    # Paired changes in ordinary specification produce distinguishable correct programs.
    for name, typ, entries in (
        ("pails", "count", [4, 9, 5]),
        ("samples", "mass", [8, 3, 10]),
        ("rates", "fee", [6, 2, 7]),
        ("scores", "mark", [13, 5, 8]),
    ):
        for agg, other in (
            ("MAX", "MIN"),
            ("MIN", "MAX"),
            ("SUM", "AVG"),
            ("AVG", "SUM"),
        ):
            prompt = f"In SQLite, write one query for the {dict(MAX='maximum', MIN='minimum', SUM='sum', AVG='mean')[agg]} {typ} in {name}({typ} INTEGER)."
            key = f"program/{name}/{agg}"
            q = f"SELECT {agg}({typ}) FROM {name};"
            with sqlite3.connect(":memory:") as db:
                db.execute(f"CREATE TABLE {name}({typ} INTEGER)")
                db.executemany(
                    f"INSERT INTO {name} VALUES (?)", [(v,) for v in entries]
                )
                expect = {
                    "MAX": max,
                    "MIN": min,
                    "SUM": sum,
                    "AVG": lambda x: sum(x) / len(x),
                }[agg]
                assert db.execute(q).fetchone()[0] == expect(entries)
            unit(
                "ordinary",
                name,
                [
                    encode(
                        key,
                        [user(prompt)],
                        answer(q),
                        foil=answer(q.replace(agg, other)),
                        label="sql",
                    )
                ],
            )
    rng = random.Random(SEED)
    lineage_checks = []
    with TemporaryDirectory() as tmp:
        for n in range(120):
            sector, noun, place, demand, stock, price, currency = SCENES[
                n % len(SCENES)
            ]
            group = f"{sector}-{n:03}"
            wanted = rng.randrange(18, 95)
            have = rng.randrange(2, wanted - 6)
            repair = rng.randrange(2, 13)
            distract = rng.randrange(2, 36)
            edit = have + rng.choice((-1, 1)) * rng.randrange(1, min(6, have))
            db = sqlite3.connect(":memory:")
            db.execute(
                "create table stock(demand integer,stock integer, price integer)"
            )
            db.execute("insert into stock values (?,?,?)", (wanted, have, repair))

            def ground(operation, new):
                db.execute("update stock set stock=?", (new,))
                return db.execute(
                    "select (demand-stock)"
                    + ("*price" if operation == "price" else "")
                    + " from stock"
                ).fetchone()[0]

            turns = []
            for variant, quantity, operation, noise in (
                ("original", have, "gap", distract),
                ("edit", edit, "gap", distract),
                ("operation", have, "price", distract),
                ("irrelevant", have, "gap", distract + 5),
                ("missing", None, "gap", distract),
            ):
                value = ground(operation, quantity)
                doc = (
                    f"{place.title()} record {n}. {noun.title()} {demand}: {wanted}. "
                    f"{noun.title()} {stock}: {quantity if quantity is not None else 'unrecorded'}. "
                    f"{price.title()}: {repair} {currency} per unit. Spare labels: {noise}."
                )
                q = (
                    "How many more do we need?"
                    if operation == "gap"
                    else "What would it cost to cover the shortfall?"
                )
                if quantity is None:
                    final = f"The {stock} quantity is missing, so the shortfall cannot be determined."
                    thought = ""
                    foil = None
                else:
                    actual = (wanted - quantity) * (
                        repair if operation == "price" else 1
                    )
                    assert actual == value
                    thought = (
                        f"{wanted} minus {quantity} leaves {wanted - quantity}."
                        + (f" Multiply by {repair}." if operation == "price" else "")
                    )
                    final = f"{value} {currency if operation == 'price' else noun}."
                    wrong = ground(operation, edit if quantity == have else have)
                    foil = answer(
                        f"{wrong} {currency if operation == 'price' else noun}.",
                        thought,
                    )
                turns.append(
                    encode(
                        group + "/" + variant,
                        [user(doc + "\n" + q)],
                        answer(final, thought),
                        foil=foil,
                        label=variant,
                    )
                )
            lineage_checks.append(
                [group, ground("gap", have), ground("gap", edit), ground("price", have)]
            )
            unit("evidence", group, turns)
            db.close()
            # Independent tool sources use unrelated operands and operations.
            group = f"dispatch-{n:03}"
            a, b, c = rng.randint(3, 15), rng.randint(16, 49), rng.randint(2, 11)
            calc = tool()
            path = Path(tmp) / f"work-{n}.csv"
            path.write_text(f"code,desk,units\nW{n},P{b},{a}\nB{n},N{a},{c}\n")
            (lookup,) = csv_tools([path], keyed=True)
            providers = [calc, lookup]
            turns = []
            messages = []

            def action(
                name, provider, args, *, foil_args=None, expect=None, error=False
            ):
                target = call(provider, **args)
                turns.append(
                    encode(
                        group + "/" + name,
                        messages,
                        target,
                        providers,
                        foil=call(provider, **foil_args) if foil_args else None,
                        label=name,
                    )
                )
                try:
                    result = provider.callback(**args)
                except (ValueError, ZeroDivisionError) as exc:
                    if not error:
                        raise
                    result = {"error": type(exc).__name__}
                assert result == expect
                messages.extend([target, observed(result)])

            def deliver(name, text):
                m = answer(text)
                turns.append(
                    encode(group + "/" + name, messages, m, providers, label=name)
                )
                messages.append(m)

            if n % 3 != 0:
                is_product = n % 3 == 1
                expr = f"{a}*{b}-{c}" if is_product else f"({a}+{c})*{b}"
                expected = (a * b - c) if is_product else (a + c) * b
                question = (
                    f"We packed {a} totes of {b} cards and removed {c} damaged cards. "
                    "Use the calculator for the total we can ship."
                    if is_product
                    else f"We had {a} service desks and added {c}. Each desk needs {b} slips. "
                    "Use the calculator to work out the total order."
                )
                messages = [user(question)]
                action(
                    "opening",
                    calc,
                    dict(steps=[expr]),
                    foil_args=dict(steps=[f"{a}+{b}-{c}"]),
                    expect=dict(results=[str(expected)], value=str(expected)),
                )
                deliver(
                    "delivery",
                    f"{expected} {'cards can ship' if is_product else 'slips are needed'}.",
                )
                messages.append(
                    user(
                        f"Use the calculator to add {a} more to that number. What's the new total?"
                    )
                )
                action(
                    "follow",
                    calc,
                    dict(steps=[f"{expected}+{a}"]),
                    expect=dict(results=[str(expected + a)], value=str(expected + a)),
                )
                deliver("own-delivery", f"The new total is {expected + a}.")
            else:
                args = dict(
                    document=path.name,
                    key_column="code",
                    key=f"W{n}",
                    value_column="desk",
                )
                messages = [
                    user(f"Read {path.name} and tell me which desk handles code W{n}.")
                ]
                # Recovery examples begin with a correct lookup attempt for a stale user-provided key.
                if n % 6 == 0:
                    messages[0] = user(
                        f"Look up old code X{n} in {path.name}. If it doesn't exist, use its replacement W{n}. Which desk handles it?"
                    )
                    action(
                        "old-code",
                        lookup,
                        dict(args, key=f"X{n}"),
                        expect={"error": "ValueError"},
                        error=True,
                    )
                val = next(
                    v
                    for v in csv.DictReader(io.StringIO(path.read_text()))
                    if v["code"] == f"W{n}"
                )["desk"]
                target = call(lookup, **args)
                turns.append(
                    encode(
                        group + "/lookup",
                        messages,
                        target,
                        providers,
                        foil=call(calc, steps=[f"{a}+{c}"]),
                        label="lookup",
                    )
                )
                result = lookup.callback(**args)
                assert result == {"value": val}
                messages.extend([target, observed(result)])
                deliver("delivery", f"Desk {val}.")
                messages.append(user("Please repeat just that desk code."))
                deliver("tool-free", val)
            unit("tools", group, turns)
    # Draw intact source units in token-deficit order, shuffling each cycle.
    costs = [len(r["p"]) + len(r["y"]) - 1 for r in rows]
    queues = {b: [] for b in MIX}
    counts = Counter()
    order = []
    while sum(counts.values()) < 590000:
        bucket = min(MIX, key=lambda b: counts[b] / MIX[b])
        if not queues[bucket]:
            queues[bucket] = list(units[bucket])
            rng.shuffle(queues[bucket])
        indices = queues[bucket].pop()
        size = sum(costs[i] for i in indices)
        if sum(counts.values()) + size > 600000:
            break
        counts[bucket] += size
        order.extend(indices)
    packed(DATA / "rows.json.gz", rows)
    save(DATA / "order.json", order)

    def audit(bucket):
        enrolled = [rows[i] for i in order if rows[i]["bucket"] == bucket]
        skills = Counter()
        for r in enrolled:
            skills[r["skill"]] += len(r["p"]) + len(r["y"]) - 1
        return dict(
            rows=len(enrolled),
            positions=counts[bucket],
            tokens_by_skill=skills,
            target_tokens=sum(len(r["y"]) for r in enrolled),
            max_target=max(len(r["y"]) for r in enrolled),
            max_sequence=max(len(r["p"]) + len(r["y"]) for r in enrolled),
            all_thinking_closed=True,
        )

    assert all(a != b and a != c for _, a, b, c in lineage_checks)
    save(
        DATA / "manifest.json",
        dict(
            seed=SEED,
            rows=digest(DATA / "rows.json.gz"),
            order=digest(DATA / "order.json"),
            inputs=inputs,
            positions=sum(counts.values()),
            unique_groups={
                b: len(set(rows[i]["source"] for u in units[b] for i in u)) for b in MIX
            },
            mix={b: audit(b) for b in MIX},
            matched_wording=dict(
                pairs=len(lineage_checks),
                different_answers_same_question=sum(
                    a != b for _, a, b, _ in lineage_checks
                ),
                lineages=len(SCENES),
            ),
            teacher="Full-vocabulary Base KL on up to eight evenly spaced ordinary answer positions per row.",
        ),
    )
    print(dict(counts), len(order), flush=True)


if __name__ == "__main__":
    prepare()
