"""Held-out transaction composition with nested rollback and a joined read-only query."""

import argparse
import itertools
import random
import sqlite3
import time

from loopqwen.io import save, read
from scripts.procedure_attempts import ROOT, OUT, BUDGET
from scripts.middle_depth_budget import worker
from scripts.procedure_panel import Reader


def case(seed, first, second, delta, undo_outer):
    rng = random.Random(f"nested-sql/{seed}")
    stores = rng.sample(("Ash", "Birch", "Elm", "Oak", "Cedar", "Maple"), 2)
    skus = rng.sample(("spools", "latches", "trays", "rollers", "hooks"), 2)
    tax = [rng.randrange(1, 4) for _ in stores]
    rows = []
    insertion = rng.sample([0, 1], 2)
    for edition in range(2):
        statements = []
        with sqlite3.connect(":memory:") as db:
            db.set_trace_callback(statements.append)
            db.execute("CREATE TABLE orders(store TEXT, item TEXT, qty INTEGER)")
            db.execute("CREATE TABLE fee(item TEXT PRIMARY KEY, extra INTEGER)")
            for i in insertion:
                db.execute(
                    "INSERT INTO orders VALUES(?,?,?)",
                    (stores[i], skus[i], (first, second)[i]),
                )
                db.execute("INSERT INTO fee VALUES(?,?)", (skus[i], tax[i]))
            db.execute("SAVEPOINT review")
            db.execute("UPDATE orders SET qty=qty+? WHERE store=?", (delta, stores[0]))
            db.execute("SAVEPOINT fee_review")
            db.execute(
                "UPDATE fee SET extra=extra+? WHERE item=?", (2 * delta, skus[0])
            )
            if undo_outer:
                db.execute("RELEASE fee_review")
                if edition == 0:
                    db.execute("ROLLBACK TO review")
            else:
                if edition == 0:
                    db.execute("ROLLBACK TO fee_review")
                db.execute("RELEASE fee_review")
            db.execute("RELEASE review")
            doc = "\n".join(statements) + "\n"
            for i, store in enumerate(stores):
                query = (
                    "SELECT qty+extra FROM orders JOIN fee USING(item) WHERE store=?"
                )
                start = time.perf_counter()
                got = db.execute(query, (store,)).fetchone()[0]
                elapsed = time.perf_counter() - start
                expected = (first, second)[i] + tax[i]
                if i == 0:
                    expected += delta * (3 if edition else 0 if undo_outer else 1)
                if got != expected:
                    raise AssertionError((doc, got, expected))
                rows.append(
                    dict(
                        world=seed,
                        edition=edition,
                        query=i,
                        outer=undo_outer,
                        prompt=doc + statements[-1] + "\nReturn the integer.\nAnswer:",
                        gold=str(got),
                        initial=str((first, second)[i] + tax[i]),
                        execution_seconds=elapsed,
                    )
                )
    return rows


def build():
    for i, args in enumerate(itertools.product((1, 2), (1, 2), (-1, 1), (True, False))):
        case(i, *args)
    rng = random.Random(82418)
    cases = [
        row
        for i in range(16)
        for row in case(
            2000 + i,
            rng.randrange(4, 17),
            rng.randrange(4, 17),
            rng.choice([-2, -1, 1, 2]),
            bool(i % 2),
        )
    ]
    save(ROOT / "nested-sql.json", cases)


def evaluate(arm):
    data = read(ROOT / "nested-sql.json")
    with worker("procedure", "nested-sql-" + arm, root=OUT, budgets=BUDGET) as guard:
        reader = Reader(arm)
        rows = []
        for row in data:
            result = reader.decode(row["prompt"], "completion", 12, guard)
            pick = result["delivered"].strip().removesuffix(".")
            rows.append(dict(**row, correct=pick == row["gold"], **result))
        save(
            OUT / "nested-sql" / (arm + ".json"),
            dict(identity=reader.identity, rows=rows),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build", "evaluate"))
    parser.add_argument("--arm", default="base")
    args = parser.parse_args()
    build() if args.action == "build" else evaluate(args.arm)
