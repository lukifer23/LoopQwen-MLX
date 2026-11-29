"""Construct the targeted second screen from fresh sources and actual learner histories."""

import csv
import io
import json
import random
import sqlite3
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from loopqwen import qwen_tools
from loopqwen.calculator_tool import execute, tool
from loopqwen.csv_tools import tools as csv_tools
from loopqwen.evaluation.mechanism import packed, unpack
from loopqwen.identity import fingerprint
from loopqwen.io import digest, read, save
from loopqwen.research.cross_view_study import tokenizer
from loopqwen.research.native_function_data import token_pair
from scripts.loopqwen_v2_common import SEED, MODELS, REPORT
from scripts.loopqwen_v2_data import DATA, MIX
from scripts.loopqwen_v2_grade import reference, check_tool
from scripts.loopqwen_v2_panel import ROOT
from scripts.program_language_material import (
    answer,
    call,
    observed,
    user,
    DOLLY,
    DOLLY_SHA,
)
from scripts.program_reasoning_material import ASDIV_SHA

OUT = DATA.parent / "loopqwen-v2-correction"


class Stream:
    def __init__(self, tok):
        self.tok = tok
        self.rows = []
        self.groups = defaultdict(list)
        self.priority = defaultdict(list)

    def row(self, skill, messages, target, tools=(), foil=None):
        material = dict(
            messages=messages, tools=qwen_tools.declarations(tools), target=target
        )
        p, y = token_pair(self.tok, material)
        assert self.tok.decode(y).count("</think>") == 1
        neg = []
        if foil is not None:
            _, w = token_pair(self.tok, material | {"target": foil})
            first = next(i for i, (a, b) in enumerate(zip(y, w)) if a != b)
            neg = [[first, w[first]]]
        return dict(skill=skill, p=p, y=y, negatives=neg)

    def add(self, bucket, source, turns, priority=False):
        indices = []
        for j, r in enumerate(turns):
            indices.append(len(self.rows))
            self.rows.append(dict(r, bucket=bucket, source=source, id=f"{source}/{j}"))
        self.groups[bucket].append(indices)
        if priority:
            self.priority[bucket].append(indices)

    def freeze(self, inputs, failures):
        rng = random.Random(90291)
        rows = self.rows
        order = []
        amounts = Counter()
        pending = {b: [] for b in MIX}
        while sum(amounts.values()) < 360000:
            b = min(MIX, key=lambda b: amounts[b] / MIX[b])
            if self.priority[b]:
                unit = self.priority[b].pop()
            else:
                if not pending[b]:
                    pending[b] = list(self.groups[b])
                    rng.shuffle(pending[b])
                unit = pending[b].pop()
            size = sum(len(rows[i]["p"]) + len(rows[i]["y"]) - 1 for i in unit)
            if sum(amounts.values()) + size > 365000:
                break
            order.extend(unit)
            amounts[b] += size
        packed(OUT / "rows.json.gz", rows)
        save(OUT / "order.json", order)
        info = {}
        for b in MIX:
            selected = [rows[i] for i in order if rows[i]["bucket"] == b]
            skills = Counter()
            for r in selected:
                skills[r["skill"]] += len(r["p"]) + len(r["y"]) - 1
            info[b] = dict(
                rows=len(selected),
                positions=amounts[b],
                tokens_by_skill=skills,
                sources=len({r["source"] for r in selected}),
                target_tokens=sum(len(r["y"]) for r in selected),
                max_target=max(len(r["y"]) for r in selected),
                max_sequence=max(len(r["p"]) + len(r["y"]) for r in selected),
                closed_targets=len(selected),
            )
        save(
            OUT / "manifest.json",
            dict(
                rows=digest(OUT / "rows.json.gz"),
                order=digest(OUT / "order.json"),
                positions=sum(amounts.values()),
                mix=info,
                seed=SEED,
                order_seed=90291,
                inputs=inputs,
                learner_failure_sources=failures,
                registered=digest(ROOT / "correction-fit.md"),
            ),
        )
        save(
            OUT / "fit.json",
            dict(
                batch=4,
                lr=0.00012,
                margin=0.25,
                serving_depth=2,
                selection="final update only",
                reg=digest(ROOT / "correction-fit.md"),
                positions=sum(amounts.values()),
                order_rows=len(order),
            ),
        )
        return info


def ordinary(stream, blocked):
    rows = sorted(
        (json.loads(s) for s in DOLLY.read_text().splitlines()),
        key=lambda r: fingerprint([90291, r]),
    )
    counts = Counter()
    for r in rows:
        category = r["category"]
        if counts[category] >= 42 or category not in (
            "open_qa",
            "closed_qa",
            "general_qa",
            "brainstorming",
            "summarization",
            "creative_writing",
            "information_extraction",
            "classification",
        ):
            continue
        q = (r["instruction"] + "\n\n" + r["context"]).strip()
        if (
            r["instruction"].lower() in blocked
            or len(q) > 2100
            or len(r["response"]) > 470
        ):
            continue
        sample = stream.row(category, [user(q)], answer(r["response"]))
        if len(sample["y"]) > 135:
            continue
        stream.add("ordinary", "fresh-dolly/" + fingerprint(r), [sample])
        counts[category] += 1
    for r in read("research/sources/human-assistance/originals.json")["splits"][
        "train"
    ]["selected"]:
        if r["question"].casefold() in blocked or len(r["answer"]) > 430:
            continue
        stream.add(
            "ordinary",
            "fresh-oasst/" + r["tree"],
            [stream.row("chat", [user(r["question"])], answer(r["answer"]))],
        )
    # Short, natural conversational turns absent from the numerical sources.
    examples = [
        (
            "I want the better one for my apartment. Can you help?",
            "Which options are you comparing, and what matters most for your apartment?",
        ),
        (
            "I've finally finished my first scarf!",
            "Congratulations! I hope you get to wear it somewhere chilly.",
        ),
        (
            "Help me tell the book club I'm running late. Just the text.",
            "I'm running a little late, but I'll see you at book club soon.",
        ),
        ("Do you know if the store is open?", "Which store and location do you mean?"),
        (
            "The plan changed. Turn ‘We'll meet at my place’ into a question about meeting at yours.",
            "Would you like to meet at your place?",
        ),
        ("Suggest two toppings for plain yogurt. Names only.", "Berries and granola."),
        (
            "Which observatory on Mercury did Galileo use?",
            "Galileo observed from Earth. He never visited Mercury.",
        ),
        (
            "What instrument did Beethoven play in the Beatles?",
            "Beethoven lived long before the Beatles and never played with them.",
        ),
    ]
    for i, (q, a) in enumerate(examples):
        stream.add(
            "ordinary",
            f"fresh-conversation/{i}",
            [stream.row("concise chat", [user(q)], answer(a))],
            True,
        )


def evidence(stream):
    rng = random.Random(90292)
    domains = [
        ("station", "boardings", "riders"),
        ("coast", "annual rainfall", "millimetres"),
        ("cooperative", "apple harvest", "baskets"),
        ("choir", "ticket sales", "tickets"),
        ("clinic desk", "paperwork", "forms"),
        ("conservatory", "new plantings", "trees"),
    ]
    for i in range(144):
        domain, kind, unit = domains[i % len(domains)]
        a, b, c, d = [rng.randint(8, 74) for _ in range(4)]
        if a + b == c + d:
            c += 2
        changed = c + d - a + (3 if a + b < c + d else -3)
        if changed <= 0:
            changed = b + 7
        records = []
        for variant, B, op, weather in (
            ("original", b, "compare", "clear"),
            ("material", changed, "compare", "clear"),
            ("operation", b, "both", "clear"),
            ("irrelevant", b, "compare", "cloudy"),
            ("missing", None, "compare", "clear"),
        ):
            body = (
                f"{domain.title()} records — {kind}. North filed {a} {unit} in spring and {B if B is not None else 'an unreported number'} in autumn. "
                f"South filed {c} in spring and {d} in autumn. Weather during the count: {weather}."
            )
            q = (
                "Which area reported the higher annual total, and what was the difference?"
                if op == "compare"
                else "What was the combined annual total across the two areas?"
            )
            if B is None:
                why = "North's autumn count is missing."
                final = "The comparison cannot be determined from the available counts."
                foil = None
            else:
                north = int(reference(f"{a}+{B}"))
                south = int(reference(f"{c}+{d}"))
                assert (north, south) == (a + B, c + d)
                why = f"North: {a} + {B} = {north}. South: {c} + {d} = {south}."
                if op == "both":
                    final = f"Together they reported {north + south} {unit}."
                    foil = answer(
                        f"Together they reported {abs(north - south)} {unit}.", why
                    )
                elif north == south:
                    final = f"The areas tied at {north} {unit} each."
                    foil = None
                else:
                    area, other = (
                        ("North", "South") if north > south else ("South", "North")
                    )
                    final = f"{area} reported {abs(north - south)} more {unit}."
                    foil = answer(
                        f"{other} reported {abs(north - south)} more {unit}.", why
                    )
            # Visible delivery includes all support on requests that require it.
            target = answer(final + " " + why, why if i % 4 == 0 else "")
            if foil is not None:
                foil = answer(foil["content"] + " " + why, why if i % 4 == 0 else "")
            records.append(
                stream.row(
                    variant,
                    [user(body + "\n" + q + " Show the figures behind your answer.")],
                    target,
                    foil=foil,
                )
            )
        stream.add("evidence", f"regional/{domain}/{i}", records)
    for i in range(72):
        count = rng.randrange(3, 14)
        rate = rng.randrange(4, 28)
        fee = rng.randrange(2, 18)
        group, usage = (
            ("studio", "recording sessions"),
            ("darkroom", "film reels"),
            ("boathouse", "launches"),
        )[i % 3]
        turns = []
        for v, n, scope, noise in (
            ("original", count, "total", fee + 3),
            ("material", count + 2, "total", fee + 3),
            ("operation", count, "usage", fee + 3),
            ("irrelevant", count, "total", fee + 10),
            ("missing", None, "total", fee + 3),
        ):
            q = (
                f"The {group} charges {rate} credits per use and a one-time {fee}-credit filing fee. "
                f"The separate annual plan costs {noise} credits. This slip lists {n if n is not None else 'an unknown number of'} {usage}. "
                + (
                    "How many credits are due on the slip including the filing fee?"
                    if scope == "total"
                    else "How many credits cover usage alone, before the fee?"
                )
            )
            if n is None:
                reply = "The number of uses is missing, so the slip total cannot be determined."
                wrong = None
            else:
                usage_cost = int(reference(f"{n}*{rate}"))
                total = int(reference(f"{n}*{rate}+{fee}"))
                assert usage_cost == n * rate and total == usage_cost + fee
                reply = (
                    f"The total due is {total} credits: {n} uses at {rate} plus the {fee}-credit fee."
                    if scope == "total"
                    else f"Usage costs {usage_cost} credits for {n} uses at {rate} credits each."
                )
                wrong = answer(
                    f"The charge is {usage_cost if scope == 'total' else total} credits."
                )
            turns.append(stream.row("scope-" + v, [user(q)], answer(reply), foil=wrong))
        stream.add("evidence", f"slip/{group}/{i}", turns)
    # Real annotated human comparisons with converse questions. Exclude earlier
    # source backgrounds, so both members of a pair are new to the candidate fit.
    pairs = unpack(Path("research/sources/qualitative-pairs/training.json.gz"))
    return pairs


def calculation_sample(stream, group, q, expr, unit, follow):
    calc = tool()
    catalog = [calc]
    val = reference(expr)
    assert calc.callback(steps=[expr])["value"] == str(val)
    messages = [user(q)]
    true = call(calc, steps=[expr])
    other = f"{expr}+1"
    rows = [
        stream.row(
            "semantic first action", messages, true, catalog, call(calc, steps=[other])
        )
    ]
    obs = calc.callback(steps=[expr])
    messages.extend([true, observed(obs)])
    tgt = answer(f"{val} {unit}." if unit else f"{val}.")
    rows.append(stream.row("delivery with unit", messages, tgt, catalog))
    if follow:
        k, style = follow
        messages.append(tgt)
        if style:
            nq = f"Use the calculator for {k} identical groups of that size. What is the combined total?"
            code = f"{val}*{k}"
            expected = val * k
        else:
            nq = f"Use the calculator to increase that result by {k}. What is the new amount?"
            code = f"{val}+{k}"
            expected = val + k
        messages.append(user(nq))
        tgt = call(calc, steps=[code])
        res = calc.callback(steps=[code])
        assert res["value"] == str(expected)
        rows.append(stream.row("own-history calculation", messages, tgt, catalog))
        messages.extend([tgt, observed(res)])
        rows.append(
            stream.row(
                "own-history delivery",
                messages,
                answer(f"{expected} {unit}.".replace(" .", ".")),
                catalog,
            )
        )
    stream.add("tools", group, rows)


def build():
    if read(REPORT / "dev/base-k2/decision.json")["passed"]:
        raise ValueError("First screen passed")
    proof = read(REPORT / "learner-fit-only/receipt.json")
    tok = tokenizer({"checkpoint": str(MODELS / "base")})
    old = unpack(DATA / "rows.json.gz") + unpack(
        Path("research/sources/middle-depth/training.json.gz")
    )
    blocked = "\n".join(tok.decode(r["p"]).casefold() for r in old)
    stream = Stream(tok)
    assert digest(DOLLY) == DOLLY_SHA
    ordinary(stream, blocked)
    pairs = evidence(stream)
    used = {
        r["source_background"]
        for r in pairs
        if any(m["background"].casefold() in blocked for m in r["members"])
    }
    for pair in sorted(pairs, key=lambda r: fingerprint([90291, r["id"]])):
        key = pair["source_background"]
        if key in used:
            continue
        used.add(key)
        turns = []
        for m in pair["members"]:
            q = (
                m["background"]
                + "\n\n"
                + m["question"]
                + " ("
                + " or ".join(m["choices"])
                + ")"
            )
            foil = next(v for v in m["choices"] if v != m["correct"])
            turns.append(
                stream.row(
                    "human relation",
                    [user(q)],
                    answer(m["correct"] + "."),
                    foil=answer(foil + "."),
                )
            )
        stream.add("evidence", "new-relation/" + key, turns)
    xml = Path("data/research_external/asdiv.xml")
    assert digest(xml) == ASDIV_SHA
    learner = read(ROOT / "learner-fit-only.json")
    held = {r["source"] for r in learner}
    rng = random.Random(90293)
    pool = sorted(
        ElementTree.parse(xml).iter("Problem"),
        key=lambda r: fingerprint([90291, r.attrib["ID"]]),
    )
    for i, r in enumerate(pool):
        key = "asdiv-" + r.attrib["ID"]
        body = r.findtext("Body") or ""
        formula = r.findtext("Formula") or ""
        raw = r.findtext("Answer") or ""
        if key in held or not body or body.casefold() in blocked:
            continue
        m = re.fullmatch(r"([0-9+*()/ -]+)\s*=\s*(\d+)", formula.strip())
        result = re.fullmatch(r"\s*(\d+)\s*(?:\(([^()]+)\))?\s*", raw)
        if not m or not result or len(m[1]) > 60:
            continue
        expr = m[1]
        unit = result[2] or ""
        try:
            recorded = reference(expr)
            executed = execute([expr])[-1]
        except (sqlite3.Error, ValueError, TypeError, SyntaxError, ZeroDivisionError):
            continue
        if recorded != executed or recorded != int(result[1]) or m[2] != result[1]:
            continue
        question = body + " " + r.findtext("Question", "")
        if i % 3:
            calculation_sample(
                stream,
                key,
                question + " Use the calculator to check.",
                expr,
                unit,
                (rng.randint(2, 8), i % 2) if i % 4 == 0 else None,
            )
        else:
            val = reference(expr)
            tgt = answer(
                f"{expr} = {val}. The answer is {val} {unit}.".replace(" .", "."),
                f"Compute {expr}.",
            )
            stream.add(
                "ordinary", key, [stream.row("human reasoning", [user(question)], tgt)]
            )
        if len(stream.groups["tools"]) >= 180:
            break
    with TemporaryDirectory() as temp:
        for i in range(64):
            p = Path(temp) / f"binder{i}.csv"
            k = f"S-{i + 15}"
            v = f"L{19 + i}"
            wrong = f"U{i}"
            alt = f"C{i}"
            name, attr = ("roll", "shade") if i % 2 else ("tag", "shelf")
            p.write_text(f"{name},{attr},old\n{k},{v},{wrong}\n{alt},R{i},V{i}\n")
            (provider,) = csv_tools([p], keyed=True)
            tools = [provider, tool()]
            args = dict(document=p.name, key_column=name, key=k, value_column=attr)
            q = f"Read {p.name}. What {attr} goes with {name} {k}?"
            is_error = i % 5 == 0
            if is_error:
                q = f"The old {name} is {wrong} and its replacement is {k}. Check the old one first; if missing, look up the replacement. Give its {attr}."
            messages = [user(q)]
            turns = []
            if is_error:
                wrong_args = dict(args, key=wrong)
                bad = call(provider, **wrong_args)
                try:
                    provider.callback(**wrong_args)
                except ValueError as exc:
                    err = {"error": type(exc).__name__}
                else:
                    raise ValueError("Missing expected actual provider error")
                turns.append(stream.row("first lookup", messages, bad, tools))
                messages.extend([bad, observed(err)])
            tgt = call(provider, **args)
            foil = call(provider, **dict(args, key_column=attr, value_column=name))
            turns.append(
                stream.row("key and return column", messages, tgt, tools, foil)
            )
            obs = provider.callback(**args)
            expected = next(
                r[attr]
                for r in csv.DictReader(io.StringIO(p.read_text()))
                if r[name] == k
            )
            assert obs == {"value": expected}
            messages.extend([tgt, observed(obs)])
            turns.append(stream.row("file delivery", messages, answer(expected), tools))
            stream.add("tools", f"binder/{i}", turns, priority=i < 4)
    failures = []
    if proof["first_action_evidence"]:
        for r in learner:
            item = unpack(
                REPORT / "learner-fit-only/k2/512" / (r["source"] + "-original.json.gz")
            )
            o = item["outputs"][0]
            t = o["turns"][0]
            if (
                check_tool(r, [t], False)["executed"]
                or "observation" not in t
                or "call" not in t
            ):
                continue
            calc = tool()
            args = t["call"]["arguments"]
            try:
                real = calc.callback(**args)
            except Exception as e:
                real = {"error": type(e).__name__}
            assert real == t["observation"]
            question = user(r["question"])
            target = call(calc, steps=[r["calc"]["expression"]])
            wrong = qwen_tools.assistant_message(
                [t["call"]],
                t["visible"].partition("<tool_call>")[0].strip(),
                t["raw"].partition("</think>")[0].strip(),
            )
            history = [question, wrong, observed(real)]
            # Fit the corrected first action, the recovery after its actual wrong
            # observation, and delivery after the real corrected provider result.
            turns = [
                stream.row(
                    "learner opening", [question], target, [calc], call(calc, **args)
                ),
                stream.row("learner recovery", history, target, [calc]),
            ]
            verified = calc.callback(steps=[r["calc"]["expression"]])
            turns.append(
                stream.row(
                    "learner delivery",
                    history + [target, observed(verified)],
                    answer(r["rubric"]),
                    [calc],
                )
            )
            stream.add("tools", r["source"], turns, True)
            failures.append(r["source"])
    inputs = {
        str(p): digest(p)
        for p in (
            DOLLY,
            xml,
            Path("research/sources/qualitative-pairs/training.json.gz"),
            Path("research/sources/human-assistance/originals.json"),
            REPORT / "learner-fit-only/receipt.json",
        )
    }
    print(stream.freeze(inputs, failures), flush=True)


if __name__ == "__main__":
    build()
