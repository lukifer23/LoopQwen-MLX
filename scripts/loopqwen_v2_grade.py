"""Source-paired grading with masked language review, executed tools and hidden SQL tests."""

import argparse
import csv
import io
import json
import re
import sqlite3
from collections import defaultdict
from fractions import Fraction

import numpy as np

from loopqwen.calculator_tool import execute
from loopqwen.evaluation.mechanism import unpack
from loopqwen.identity import fingerprint
from loopqwen.io import digest, read, save
from scripts.loopqwen_v2_common import REPORT
from scripts.loopqwen_v2_panel import FAMILIES, ROOT


def reference(expr):
    # Force real division in SQLite. Recover the bounded rational used by the local provider.
    if not re.fullmatch(r"[0-9+*/(). -]+", expr):
        raise ValueError(expr)
    with sqlite3.connect(":memory:") as db:
        sql = re.sub(r"\d+(?:\.\d+)?", lambda m: "CAST(" + m[0] + " AS REAL)", expr)
        value = db.execute("SELECT " + sql).fetchone()[0]
        return Fraction(value).limit_denominator(1_000_000)


def semantic(args, spec):
    steps = args.get("steps", [])
    try:
        want = Fraction(reference(spec["expression"]))
        if execute(steps)[-1] != want:
            return False
        # A multiplication factor can be represented by the count of repeated
        # addends. Confirm both the repeated source value and its exact multiplicity.
        product = re.fullmatch(r"\s*(\d+)\s*\*\s*(\d+)\s*", spec["expression"])
        if product and len(steps) == 1:
            terms = [x.strip() for x in steps[0].strip().strip("()").split("+")]
            a, b = product.groups()
            if (len(terms) == int(a) and set(terms) == {b}) or (
                len(terms) == int(b) and set(terms) == {a}
            ):
                return True
        # Intervene on each enrolled operand separately. Constants with the same
        # returned value do not count as a grounded calculation.
        for n in spec["operands"]:
            pattern = rf"(?<![\w.]){n}(?![\w.])"
            shift = lambda s: re.sub(pattern, str(n + 2), s)
            if (
                execute([shift(s) for s in steps])[-1]
                != execute([shift(spec["expression"])])[-1]
            ):
                return False
        return True
    except (
        ValueError,
        TypeError,
        IndexError,
        ZeroDivisionError,
        SyntaxError,
        OverflowError,
    ):
        return False


def check_tool(row, turns, follow):
    target = (
        (row.get("follow") if follow else row.get("calc")) if "csv" not in row else None
    )
    c = row.get("csv")
    if c:
        lookup = next(
            r
            for r in csv.DictReader(io.StringIO(c["text"]))
            if r[c["column"]] == c["key"]
        )
        gold = lookup[c["target"]]
    else:
        gold = str(reference(target["expression"]))
    valid = good_result = complete = False
    for t in turns:
        calls = t.get("calls", [t["call"]] if "call" in t else [])
        obs = t.get("observations", [t["observation"]] if "observation" in t else [])
        if not obs:
            # The session can record parsed calls that fail schema validation before execution.
            continue
        for act, o in zip(calls, obs, strict=True):
            args = act["arguments"]
            matches = (
                (
                    act["name"] == "csv_lookup"
                    and args
                    == dict(
                        document=c["file"],
                        key_column=c["column"],
                        key=c["key"],
                        value_column=c["target"],
                    )
                )
                if c
                else (act["name"] == "calculate" and semantic(args, target))
            )
            observed = str(o.get("value")) == gold
            valid |= matches
            good_result |= observed
            complete |= matches and observed
    return dict(
        semantic_call=valid,
        reference_seen=good_result,
        executed=complete,
        expected=gold,
    )


def literal(text):
    match = re.fullmatch(
        r"```(?:sqlite|sql|json)?\s*\n(.*?)\n```", text.strip(), re.S | re.I
    )
    return (match[1] if match else text).strip()


def sql_pass(stmt, spec):
    if len(stmt) > 4096 or not re.match(r"(?i)^(select|with)\b", stmt):
        return False
    for records in spec["sets"]:
        with sqlite3.connect(":memory:") as db:
            ddl = spec["ddl"]
            db.execute("CREATE TABLE " + ddl)
            if records:
                db.executemany(
                    "INSERT INTO "
                    + ddl.split("(")[0]
                    + " VALUES ("
                    + ",".join("?" for _ in records[0])
                    + ")",
                    records,
                )
            gold = db.execute(spec["query"]).fetchall()
            db.commit()
            allowed = {
                "min",
                "max",
                "sum",
                "avg",
                "count",
                "coalesce",
                "total",
                "ifnull",
            }

            def permit(code, a, b, *_):
                ok = code in (sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT) or (
                    code == sqlite3.SQLITE_FUNCTION and b in allowed
                )
                return sqlite3.SQLITE_OK if ok else sqlite3.SQLITE_DENY

            db.set_authorizer(permit)
            db.set_progress_handler(lambda: 1, 10000)
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 16384)
            try:
                if db.execute(stmt).fetchmany(len(gold) + 1) != gold:
                    return False
            except sqlite3.Error:
                return False
    return True


def special(row, text):
    if "sql" in row:
        return sql_pass(literal(text), row["sql"])
    if "object" in row:
        try:
            return json.dumps(json.loads(literal(text)), sort_keys=True) == json.dumps(
                row["object"], sort_keys=True
            )
        except (ValueError, RecursionError):
            return False
    return None


def review(split, arms, cap, diagnose=False):
    pack = {}
    items = {}
    suite = read(ROOT / (split + ".json"))
    for r in suite:
        if diagnose and r["family"] not in ("tools", "documents"):
            continue
        for arm in arms:
            file = (
                REPORT
                / split
                / (arm + ("-observation" if diagnose else ""))
                / str(cap)
                / (r["source"] + "-" + r["variant"] + ".json.gz")
            )
            x = unpack(file)
            evaluations = []
            for j, out in enumerate(x["outputs"]):
                answer = out["answer"] or ""
                rubric = (
                    r["rubric"]
                    if not j
                    else r["follow"].get(
                        "rubric", "Correct updated result using own previous result."
                    )
                )
                tools = check_tool(r, out["turns"], j) if r["family"] == "tools" else {}
                if tools:
                    rubric += " Required delivered value: " + tools["expected"] + "."
                q = x["prompts"][: j + 1]
                packet = dict(
                    question=q,
                    prior_answers=[o["answer"] for o in x["outputs"][:j]],
                    rubric=rubric,
                    answer=answer,
                )
                key = fingerprint(packet)[:16]
                credited = special(r, answer)
                if out["status"] != "answered":
                    credited = False
                if credited is None and key not in pack:
                    pack[key] = packet
                evaluations.append(dict(key=key, automatic=credited, **tools))
            items[r["source"], r["variant"], arm] = dict(
                trace=x, grades=evaluations, trace_sha=digest(file)
            )
    for r in suite:
        if (r["source"], r["variant"], arms[0]) in items:
            assert (
                len(
                    {
                        items[r["source"], r["variant"], a]["trace"]["initial_prompt"]
                        for a in arms
                    }
                )
                == 1
            )
    return dict(sorted(pack.items())), items


def group_rows(scores, arms):
    groups = defaultdict(lambda: defaultdict(list))
    for x in scores:
        groups[x["family"], x["source"]][x["arm"]].append(x)
    return {
        f: np.array(
            [
                [np.mean([r["success"] for r in g[a]]) for a in arms]
                for (family, _), g in groups.items()
                if family == f
            ]
        )
        for f in FAMILIES
    }


def intervals(families):
    rng = np.random.default_rng(81027)
    draws = []

    def summary(means, boot):
        b, c = means
        d = boot[:, 1] - boot[:, 0]
        rel = (
            None
            if (boot[:, 0] == 0).any()
            else np.quantile(d / boot[:, 0], [0.025, 0.975]).tolist()
        )
        return dict(
            base=b,
            candidate=c,
            delta=c - b,
            relative=(c - b) / b if b else None,
            paired95=np.quantile(d, [0.025, 0.975]).tolist(),
            relative95=rel,
        )

    result = {}
    for f, arr in families.items():
        if not len(arr):
            continue
        sampled = arr[rng.integers(len(arr), size=(10000, len(arr)))].mean(axis=1)
        draws.append(sampled)
        result[f] = summary(arr.mean(axis=0), sampled)
    macro = summary(
        np.mean([a.mean(axis=0) for a in families.values() if len(a)], axis=0),
        np.mean(draws, axis=0),
    )
    return dict(families=result, macro=macro)


def finish(split, arms, cap, diagnose):
    pack, data = review(split, arms, cap, diagnose)
    out = REPORT / split / ("observation" if diagnose else "-".join(arms))
    out.mkdir(parents=True, exist_ok=True)
    save(out / "masked.json", pack)
    judged = read(out / "judgments.json") if (out / "judgments.json").exists() else {}
    if set(judged) != set(pack):
        print(f"{len(pack)} blinded answer rubrics in {out}/masked.json")
        return
    scores = []
    for (source, var, arm), item in data.items():
        x = item["trace"]
        grades = item["grades"]
        for g in grades:
            g["delivered"] = (
                bool(judged[g["key"]][0]) if g["automatic"] is None else g["automatic"]
            )
            g["credit"] = g["delivered"] and (diagnose or g.get("executed", True))
        success = all(g["credit"] for g in grades)
        deadline = x["deadline_s"]
        scores.append(
            dict(
                source=source,
                variant=var,
                arm=arm,
                family=x["family"],
                success=success,
                by_deadline=success and x["seconds"] <= deadline,
                time_to_correct=min(x["seconds"], deadline) if success else deadline,
                seconds=x["seconds"],
                tokens=sum(
                    len(t["token_ids"]) for o in x["outputs"] for t in o["turns"]
                ),
                grades=grades,
                trace=item["trace_sha"],
            )
        )
    save(out / "scores.json", scores)
    save(
        out / "intervals.json",
        dict(
            full=intervals(group_rows(scores, arms)),
            deadline=intervals(
                group_rows([dict(s, success=s["by_deadline"]) for s in scores], arms)
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split")
    p.add_argument("arms", nargs=2)
    p.add_argument("--cap", type=int, default=512)
    p.add_argument("--observation", action="store_true")
    a = p.parse_args()
    finish(a.split, a.arms, a.cap, a.observation)
