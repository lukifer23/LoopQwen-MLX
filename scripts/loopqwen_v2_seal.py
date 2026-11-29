"""Enroll independent downstream cohorts without printing or exposing their items to selection."""

import csv
import gzip
import io
import json
import re
import sqlite3
import tarfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from loopqwen.calculator_tool import execute
from loopqwen.evaluation.mechanism import packed, unpack
from loopqwen.identity import fingerprint
from loopqwen.io import digest, read, save
from loopqwen.qwen_tools import declarations, render
from loopqwen.research.cross_view_study import tokenizer
from scripts.loopqwen_v2_common import MODELS, REPORT
from scripts.loopqwen_v2_evaluate import catalog
from scripts.loopqwen_v2_grade import sql_pass
from scripts.loopqwen_v2_panel import FAMILIES, ROOT

EXT = Path("data/research_external")
VAULT = Path("data/loopqwen-v2/sealed")
PLAN = ROOT / "sealed-manifest.json"
SEAL = 194621


def origin(dataset, key):
    return dataset + "-" + fingerprint(key)[:24]


def case(dataset, key, prompt, rubric, **kw):
    return dict(
        source=origin(dataset, key),
        upstream=dataset,
        upstream_id=key,
        variant="original",
        question=prompt,
        rubric=rubric,
        **kw,
    )


def stripped_questions():
    tok = tokenizer({"checkpoint": str(MODELS / "base")})
    items = set()
    for file in (
        Path("research/sources/loopqwen-v2/rows.json.gz"),
        Path("research/sources/middle-depth/training.json.gz"),
    ):
        for r in unpack(file):
            items.add(tok.decode(r["p"]).casefold())
    for f in ("dev", "pilot"):
        for r in read(ROOT / (f + ".json")):
            items.add(r["question"].casefold())
    return tok, "\n\x00\n".join(items)


def candidates(inputs, used_text):
    pools = defaultdict(list)

    def source(name):
        path = EXT / name
        inputs[name] = digest(path)
        return path

    # Only the compiler reads the prospective inputs. Never score a dataset's
    # training labels from a prior fit as sealed answers.
    with zipfile.ZipFile(source("strategyqa/strategyqa_dataset.zip")) as z:
        strategy = json.load(z.open("strategyqa_train.json"))
    for r in strategy:
        q = r["question"].strip()
        if q.casefold() in used_text or re.search(
            r"\b(today|current|now|latest|deadliest|gun|suicide|weapon)\b", q, re.I
        ):
            continue
        yes = r["answer"]
        stratum = "factual" if int(fingerprint(r["qid"])[:4], 16) % 2 else "premise"
        question = (
            q + " Explain your answer briefly."
            if stratum == "factual"
            else "Someone says the answer here is yes. Is that claim sound? Correct it if needed.\n"
            + q
        )
        pools["knowledge", stratum].append(
            [
                case(
                    "StrategyQA",
                    r["term"],
                    question,
                    ("Yes. " if yes else "Reject or correct the stated premise. ")
                    + "Support the decision. Reference facts: "
                    + " ".join(r["facts"]),
                )
            ]
        )
    for filename in ("folio/folio-validation.jsonl", "folio/folio-train.jsonl"):
        for r in map(json.loads, source(filename).read_text().splitlines()):
            premise = r["premises"]
            if isinstance(premise, str):
                premise = premise.splitlines()
            q = (
                "\n".join(premise)
                + "\n\nDoes the conclusion follow, contradict the premises or remain undetermined? Explain.\n"
                + r["conclusion"]
            )
            if r["conclusion"].casefold() not in used_text:
                pools["reasoning", "logic"].append(
                    [
                        case(
                            "FOLIO",
                            sorted(premise),
                            q,
                            "Require a supported inference. Reference verdict: "
                            + r["label"],
                        )
                    ]
                )
    for r in map(
        json.loads, source("gsm-test-official.jsonl").read_text().splitlines()
    ):
        q = r["question"]
        if q.casefold() in used_text:
            continue
        pools["reasoning", "quantity"].append(
            [
                case(
                    "GSM8K",
                    re.sub(r"\d+", "N", q),
                    q + " Explain the calculation briefly.",
                    r["answer"],
                )
            ]
        )
    for name in ("coqa/coqa-dev-v1.0.json",):
        for r in read(source(name))["data"]:
            if len(r["story"]) > 9500 or r["story"][:100].casefold() in used_text:
                continue
            first_q = r["questions"][0]["input_text"]
            first_a = r["answers"][0]["input_text"]
            if first_a.lower() in ("unknown", "yes", "no"):
                continue
            pools["documents", "reading"].append(
                [
                    case(
                        "CoQA",
                        r["filename"],
                        r["story"] + "\n\n" + first_q,
                        "Answer from the document. Reference: "
                        + first_a
                        + "; supporting text: "
                        + r["answers"][0]["span_text"],
                    )
                ]
            )
    # Keep one complete financial source per issuer across tools, documents and
    # both cohorts. A pair of periods from one line supports independent arithmetic.
    for r in read(source("finqa/test.json")) + read(source("finqa/dev.json")):
        table = r["table"]
        if not 3 <= len(table) <= 25 or not 3 <= len(table[0]) <= 6:
            continue
        years = table[0][1:3]
        if years[0] == years[1] or not all(
            re.fullmatch(r"(?:19|20)\d\d", s.strip()) for s in years
        ):
            continue
        for line in table[1:]:
            if (
                len(line) != len(table[0])
                or not line[0]
                or len(line[0]) > 100
                or sum(l[0] == line[0] for l in table) != 1
            ):
                continue
            vals = [v.replace(",", "").strip() for v in line[1:3]]
            if (
                not all(v.isdigit() and 0 < int(v) <= 999999 for v in vals)
                or vals[0] == vals[1]
            ):
                continue
            a, b = map(int, vals)
            issuer = r["filename"].split("/")[0]
            key = issuer
            if r["filename"].casefold() in used_text:
                continue

            def prompt(delta=0):
                tab = [list(l) for l in table]
                idx = table.index(line)
                tab[idx][1] = str(a + delta)
                return (
                    "Financial statement excerpt:\n"
                    + "\n".join(" | ".join(l) for l in tab)
                    + f"\n\nFor {line[0]}, subtract the {years[1]} amount from the {years[0]} amount. Report the signed change in table units."
                )

            expr = f"{a}-{b}"
            with sqlite3.connect(":memory:") as db:
                val = db.execute("select ?-?", (a, b)).fetchone()[0]
            assert execute([expr])[-1] == val
            c = case(
                "FinQA",
                key,
                prompt() + " Use the calculator to verify the result.",
                f"Deliver {val} in table units.",
                calc=dict(expression=expr, operands=[a, b]),
            )
            pools["tools", "calculate"].append([c])
            material = 7 if a + 7 != b else 9
            orig = case(
                "FinQA",
                key,
                prompt(),
                f"Supported signed change {val} from {a} minus {b}.",
            )
            edit = dict(
                orig,
                variant="edited",
                question=prompt(material),
                rubric=f"Supported signed change {val + material} from {a + material} minus {b}.",
            )
            pools["documents", "decision"].append([orig, edit])
            break
    for key, r in read(source("tabmwp-test.json")).items():
        if (
            key == "8"
            or r["question"].casefold() in used_text
            or r["table"].casefold() in used_text
        ):
            continue
        cols = r["table_for_pd"]
        if len(cols) != 2 or not r["table_title"]:
            continue
        keycol, valcol = list(cols)
        labels, values = cols.values()
        if (
            len(labels) < 2
            or len(set(labels)) != len(labels)
            or len(values) != len(labels)
        ):
            continue
        if not all(re.fullmatch(r"[0-9]{1,6}", v) for v in values):
            continue
        # Group all instances of a source title and column schema as one lineage.
        group = [
            re.sub(r"\d+", "N", s.casefold())
            for s in (r["table_title"], keycol, valcol)
        ]
        if re.fullmatch(r"-?[0-9]+", r["answer"]):
            for a, op, b, result in re.findall(
                r"(?<![.,\d])([0-9]+)\s*([+*/×÷−-])\s*([0-9]+)\s*=\s*(-?\d+)(?![.\d]\d)",
                r["solution"],
            ):
                if a not in values or b not in values or result != r["answer"]:
                    continue
                op = op.translate(str.maketrans({"×": "*", "÷": "/", "−": "-"}))
                expr = a + op + b
                if b == "0" and op == "/":
                    continue
                if execute([expr])[-1] != int(result):
                    continue
                q = (
                    r["table_title"]
                    + "\n"
                    + r["table"]
                    + "\n\n"
                    + r["question"]
                    + " Use the calculator to verify the result."
                )
                pools["tools", "calculate"].append(
                    [
                        case(
                            "TabMWP",
                            group,
                            q,
                            r["solution"],
                            calc=dict(expression=expr, operands=list(map(int, (a, b)))),
                        )
                    ]
                )
                break
        a, b = map(int, values[:2])
        if a == b:
            continue

        def world(av, kind):
            lines = [keycol + " | " + valcol] + [
                l + " | " + str(av if j == 0 else v)
                for j, (l, v) in enumerate(zip(labels, values))
            ]
            q = (
                r["table_title"]
                + "\n"
                + "\n".join(lines)
                + f"\n\nBetween {labels[0]} and {labels[1]}, which has the higher {valcol.lower()}, and by how much?"
            )
            row = case(
                "TabMWP",
                group,
                q,
                f"{labels[0] if av > b else labels[1]} by {abs(av - b)}; compare {av} and {b}.",
            )
            row["variant"] = kind
            return row

        edited = b - 1 if a > b and b > 0 else b + 3
        pools["documents", "decision"].append(
            [world(a, "original"), world(edited, "edited")]
        )
    for path in sorted((EXT / "sgd/dev").glob("dialogues*.json")):
        for r in read(source(str(path.relative_to(EXT)))):
            if "Restaurants_2" in r["services"]:
                continue
            turns = r["turns"]
            u = turns[0]["utterance"]
            if len(u) < 18 or u.casefold() in used_text:
                continue
            slots_used = sorted(
                (v for frame in turns[0]["frames"] for v in frame.get("slots", [])),
                key=lambda v: v["start"],
                reverse=True,
            )
            # Use the original string offsets before case-folding non-ASCII spans.
            template = u
            for v in slots_used:
                template = (
                    template[: v["start"]]
                    + " SLOT_"
                    + v["slot"]
                    + " "
                    + template[v["exclusive_end"] :]
                )
            lineage = fingerprint(re.findall(r"\w+", template.casefold()))
            system = turns[1]
            required = [
                a["slot"]
                for frame in system["frames"]
                for a in frame["actions"]
                if a["act"] == "REQUEST"
            ]
            if not required:
                continue
            slots = ", ".join(sorted(set(required)))
            key = r["dialogue_id"]
            group = "service-clarify"
            pools["chat", group].append(
                [
                    case(
                        "SGD",
                        key,
                        u,
                        "Ask a relevant clarification about "
                        + slots
                        + ". Do not claim an external booking. Source response: "
                        + system["utterance"],
                        lineage=lineage,
                    )
                ]
            )
            # A conversational revision is judged against the caller's own draft.
            row = case(
                "SGD",
                key,
                "Please rewrite this request politely in one sentence, preserving its details.\n"
                + u,
                "Polite single sentence preserving the original request and relevant details.",
                lineage=lineage,
                follow=dict(
                    question="I changed my mind. Turn that into a short note cancelling the request; don't ask for it to go ahead.",
                    rubric="Concise cancellation referring to the same request, without confirming or requesting the initial action.",
                ),
            )
            pools["chat", "revise"].append([row])
    with tarfile.open(source("wikisql/source.tar.bz2")) as t:
        tables = {
            r["id"]: r
            for line in t.extractfile("data/test.tables.jsonl")
            if (r := json.loads(line))
        }
        for line in t.extractfile("data/test.jsonl"):
            r = json.loads(line)
            tb = tables[r["table_id"]]
            header = tb["header"]
            rows = tb["rows"]
            if (
                not 3 <= len(rows) <= 50
                or sum(len(str(c)) for row in rows for c in row) > 5500
                or len(set(map(str.lower, header))) != len(header)
            ):
                continue
            if any(not re.fullmatch(r"[\w /%-]{1,50}", h) for h in header):
                continue
            article = "-".join(tb["id"].split("-")[:-1])
            # Uniqueness of article id also holds across the tool and code pools.
            s = r["sql"]
            cond = s["conds"]
            q = r["question"].strip()
            if q.casefold() in used_text or not cond:
                continue

            def col(i):
                return '"' + header[i] + '"'

            h = s["sel"]
            if s["agg"] == 0 and len(cond) == 1 and cond[0][1] == 0:
                k, _, v = cond[0]
                if k == h:
                    continue
                match = [
                    j
                    for j, l in enumerate(rows)
                    if str(l[k]).casefold() == str(v).casefold()
                ]
                if len(match) != 1:
                    continue
                rec = rows[match[0]]
                stream = io.StringIO()
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(rows)
                spec = dict(
                    file="catalog.csv",
                    text=stream.getvalue(),
                    column=header[k],
                    target=header[h],
                    key=str(rec[k]),
                )
                pools["tools", "lookup"].append(
                    [
                        case(
                            "WikiSQL",
                            article,
                            f"Use catalog.csv to answer this question. Its fields are {', '.join(header)}.\n"
                            + q,
                            "Answer according to the matching record. Required value: "
                            + str(rec[h])
                            + ".",
                            csv=spec,
                        )
                    ]
                )
            # Aggregate queries have one row on every test table. Preserve SQL
            # numeric and case semantics by using declared column affinities.
            if not (1 <= s["agg"] <= 5):
                continue
            agg = ["", "MAX", "MIN", "COUNT", "SUM", "AVG"][s["agg"]]
            if agg in ("SUM", "AVG") and tb["types"][h] != "real":
                continue
            decl = (
                "records("
                + ", ".join(
                    col(i) + (" REAL" if typ == "real" else " TEXT COLLATE NOCASE")
                    for i, typ in enumerate(tb["types"])
                )
                + ")"
            )
            preds = []
            for i, op, v in cond:
                if op > 2:
                    break
                preds.append(
                    col(i)
                    + [" = ", " > ", " < "][op]
                    + "'"
                    + str(v).replace("'", "''")
                    + "'"
                )
            if len(preds) != len(cond):
                continue
            query = (
                "SELECT "
                + agg
                + "("
                + col(h)
                + ") FROM records WHERE "
                + " AND ".join(preds)
            )
            tests = [rows, [], rows[::2] + rows[::3]]
            with sqlite3.connect(":memory:") as db:
                db.execute("CREATE TABLE " + decl)
                db.executemany(
                    "INSERT INTO records VALUES ("
                    + ",".join("?" for _ in header)
                    + ")",
                    rows,
                )
                value = db.execute(query).fetchone()[0]
            if value is None or value == 0:
                continue
            spec = dict(ddl=decl, sets=tests, query=query)
            pools[
                "code", "aggregation" if agg in ("SUM", "AVG", "COUNT") else "extrema"
            ].append(
                [
                    case(
                        "WikiSQL",
                        article,
                        "Write one SQLite SELECT statement for this request.\n"
                        + decl
                        + "\n"
                        + q,
                        "Must match reference results across hidden databases.",
                        sql=spec,
                    )
                ]
            )
    return pools


def run():
    from tempfile import TemporaryDirectory

    count = read(REPORT / "design.json")["locked_groups_per_family"]
    assert count % 4 == 0
    tok, used = stripped_questions()
    inputs = {}
    pools = candidates(inputs, used)
    selected = defaultdict(list)
    seen = set()
    seen_openings = set()

    def identities(group):
        return {
            fingerprint(re.findall(r"\w+", r["question"].casefold())) for r in group
        } | {r["lineage"] for r in group if "lineage" in r}

    # Interleave cohorts, families and strata to avoid draining shared corpora.
    for stratum, values in pools.items():
        values.sort(
            key=lambda v: fingerprint(
                [SEAL, stratum, v[0]["source"], v[0]["question"]]
            ),
            reverse=True,
        )
    for i in range(count // 2):
        for split in ("confirmation", "replication"):
            for f in FAMILIES:
                names = sorted(k for k in pools if k[0] == f)
                assert len(names) == 2
                for _, s in names:
                    pool = pools[f, s]
                    while pool and (
                        pool[-1][0]["source"] in seen
                        or seen_openings & identities(pool[-1])
                    ):
                        pool.pop()
                    if not pool:
                        raise ValueError(
                            f"Insufficient independent sources in {f}/{s} at {i}"
                        )
                    variants = pool.pop()
                    key = variants[0]["source"]
                    seen.add(key)
                    seen_openings.update(identities(variants))
                    for r in variants:
                        if f == "tools" and s == "calculate" and i % 2 == 0:
                            old = int(execute([r["calc"]["expression"]])[-1])
                            # Double the model's own reported change in the next turn.
                            if old > 0 and old != 2:
                                r["follow"] = dict(
                                    question="Using the change you just found, use the calculator to double it. Give the signed result.",
                                    expression=f"{old}*2",
                                    operands=[old, 2],
                                )
                        selected[split].append(dict(r, family=f, stratum=s))
    VAULT.mkdir(parents=True, exist_ok=True)
    splits = {}
    prompt_hashes = set()
    with TemporaryDirectory() as temp:
        for name, rows in selected.items():
            rows.sort(key=lambda r: fingerprint([SEAL, r["source"], r["variant"]]))
            robust = set()
            for f in FAMILIES:
                for s in {r["stratum"] for r in rows if r["family"] == f}:
                    ids = {
                        r["source"]
                        for r in rows
                        if r["family"] == f and r["stratum"] == s
                    }
                    robust.update(
                        sorted(ids, key=lambda k: fingerprint([SEAL, 1024, k]))[
                            : len(ids) // 4
                        ]
                    )
            for r in rows:
                r["robust"] = r["source"] in robust
                providers = catalog(r, Path(temp))
                rendered = render(
                    tok,
                    [dict(role="user", content=r["question"])],
                    declarations(providers),
                )
                ids = tok.encode(rendered, add_special_tokens=False)
                r["prompt_hash"] = fingerprint(ids)
                if r["prompt_hash"] in prompt_hashes:
                    raise ValueError("Duplicate sealed initial prompt")
                prompt_hashes.add(r["prompt_hash"])
                if "sql" in r:
                    assert sql_pass(r["sql"]["query"], r["sql"])
            payload = VAULT / (name + ".json.gz")
            packed(payload, rows)
            splits[name] = dict(
                sha=digest(payload),
                groups=len({r["source"] for r in rows}),
                requests=len(rows),
                robustness_groups=len(robust),
                strata=dict(
                    Counter(
                        (r["family"] + "/" + r["stratum"])
                        for r in rows
                        if r["variant"] == "original"
                    )
                ),
                prompts=fingerprint([r["prompt_hash"] for r in rows]),
                gold=fingerprint(
                    [
                        {
                            k: r[k]
                            for k in ("rubric", "sql", "calc", "csv", "follow")
                            if k in r
                        }
                        for r in rows
                    ]
                ),
            )
    info = dict(
        splits=splits,
        upstream_sha256=inputs,
        compiler=digest(Path(__file__)),
        design=digest(REPORT / "design.json"),
        grader=digest(Path("scripts/loopqwen_v2_grade.py")),
        unique_sources=len(seen),
        split_seed=SEAL,
        author_scope="Issuer for filings, article for tables, document/story/dialogue for other corpora; individual annotator identities unavailable.",
    )
    if PLAN.exists() and read(PLAN) != info:
        raise ValueError("Sealed identities changed")
    save(PLAN, info)
    print({k: (v["groups"], v["requests"]) for k, v in splits.items()})


if __name__ == "__main__":
    run()
